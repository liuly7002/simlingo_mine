"""SimLingo-Mine / LeapVAD-style scene token pretraining.
Place in the repository root, edit CFG, run: python train_scene_encoder.py
No language, BEV, path or route labels required. No modifications to SimLingo.
"""
import os
import copy
import gzip
import json
import math
import random
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ===================== USER CONFIGURATION =====================
CFG = dict(
    # Point to one or more collected dataset roots (containing data/mine_train etc.).
    # Explicit TRAIN_ROOTS / VAL_ROOTS take precedence. Never split by individual frame.
    DATA_ROOTS=[],  # unused when explicit train/val roots are configured
    TRAIN_ROOTS=['/media/kemove/8T/ll/2/datasets/train'],
    VAL_ROOTS=['/media/kemove/8T/ll/2/datasets/val'],
    MODEL_PATH='/media/kemove/8T/ll/2/InternVL2-1B',
    LOCAL_FILES_ONLY=True,
    OUTPUT_DIR='outputs/scene_encoder',
    RESUME='',  # full path to last.pt, or empty
    GPUS=[0, 1, 2, 3],  # visible CUDA indices
    MASTER_PORT='29631',
    BATCH_SIZE=8,       # per GPU, global batch = 32
    NUM_WORKERS=4,      # per GPU
    EPOCHS=20,
    LR=1e-3,          # trainable head only, not the frozen vision backbone
    WEIGHT_DECAY=1e-4,
    SEED=9876,
    DT=0.25,
    HORIZON=10,
    SKIP_FIRST=10,
    FRAME_STRIDE=1,
    FILTER_ROUTE_RESULTS=True,  # same criterion as original dataloader when results exist
    ALLOW_MISSING_RESULTS=False,  # enable only if expert routes independently verified
    CUT_BOTTOM=True,   # same crop as SimLingo seed1/debug configs
    IMAGE_SIZE=448,
    NUM_PATCHES=2,
    USE_TARGET_POINTS=True,  # also include current target_point and target_point_next
    USE_NEXT_COMMAND=True,
    USE_TERRAIN_STATE=True,  # global elevation, pitch, roll from CURRENT ego_matrix
    # Train-only statistics from summary.json (102850 samples).
    # Order: speed [m/s], global elevation [m], pitch [deg], roll [deg].
    EGO_STATE_MEAN=(3.686601161956787, 93.69187927246094, 0.24382837116718292, 0.09502006322145462),
    EGO_STATE_STD=(2.321834087371826, 62.320953369140625, 3.3055686950683594, 0.6041542291641235),
    TARGET_SCALE=20.0,
    POOL='attention',  # attention or max
    MOMENTUM=0.999,
    QUEUE_SIZE=4096,
    TEMPERATURE=0.07,
    # Train distribution: 42.749% lateral and 24.42% longitudinal positive pairs.
    # Strict RMS < threshold, in physical units (labels are NOT standardized).
    LAT_POS_THRESHOLD=0.2,   # metres
    LON_POS_THRESHOLD=1.0,  # m/s
    LAT_WEIGHT=1.0,
    LON_WEIGHT=1.0,
    # LeapVAD Eq.(2) denominator contains NEGATIVES ONLY. 'infonce' is an optional baseline.
    LOSS_MODE='leapvad',  # 'leapvad' or 'infonce'
    VAL_MAX_SAMPLES=2048,  # deterministic subset across validation runs; 0 = all
    VAL_TOPK=5,
    VAL_BEST_CROSS_ROUTE=True,  # select best using cross-route retrieval, not adjacent frames
    LOG_EVERY=50,
    BF16=True,
)
# ==============================================================


def read_json(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def route_dirs(roots):
    out = set()
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f'Invalid dataset root: {root}')
        candidates = [root / 'measurements'] if (root / 'measurements').is_dir() else root.rglob('measurements')
        for p in candidates:
            if p.is_dir() and (p.parent / 'rgb').is_dir():
                out.add(p.parent.resolve())
    return sorted(out)


def route_split(cfg):
    if cfg['TRAIN_ROOTS'] or cfg['VAL_ROOTS']:
        if not cfg['TRAIN_ROOTS'] or not cfg['VAL_ROOTS']:
            raise ValueError('Set both TRAIN_ROOTS and VAL_ROOTS.')
        train, val = route_dirs(cfg['TRAIN_ROOTS']), route_dirs(cfg['VAL_ROOTS'])
    else:
        routes = route_dirs(cfg['DATA_ROOTS'])
        train = [p for p in routes if 'mine_train' in p.parts]
        val = [p for p in routes if 'mine_val' in p.parts]
        unused = len(routes) - len(train) - len(val)
        if unused:
            print(f'Ignored {unused} routes outside mine_train / mine_val; use explicit roots if needed.')
    if not train or not val or set(train) & set(val):
        raise ValueError('Need disjoint nonempty train/val route directories. Set explicit roots.')
    return train, val


def route_is_valid(route, cfg):
    if not cfg['FILTER_ROUTE_RESULTS']:
        return True
    p = route / 'results.json.gz'
    if not p.is_file():
        p = route / 'results.json'
    if not p.is_file():
        return cfg['ALLOW_MISSING_RESULTS']
    try:
        r = read_json(p)
        if r['scores']['score_composed'] >= 100.0:
            return True
        inf = r['infractions']
        return (r['scores']['score_route'] > 94.0 and
                r['num_infractions'] == len(inf['min_speed_infractions']) + len(inf['outside_route_lanes']))
    except (OSError, EOFError, ValueError, KeyError, TypeError) as e:
        print(f'Invalid result file {p}: {e}')
        return False


def future_labels(matrices, dt):
    """Exact unaugmented SimLingo get_waypoints transform, future frames 1..10."""
    m = np.asarray(matrices, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (4, 4) or not np.isfinite(m).all():
        raise ValueError('ego_matrix must be finite 4x4 matrices')
    p = (m[0, :3, :3].T @ (m[1:, :3, 3] - m[0, :3, 3]).T).T[:, :2]
    step = np.diff(np.vstack((np.zeros((1, 2)), p)), axis=0)
    y = p[:, 1]  # signed displacement from CURRENT ego longitudinal axis, not route CTE
    v = np.linalg.norm(step, axis=1) / dt  # planar travel speed, matches SimLingo convention
    return p.astype(np.float32), np.stack((y, v)).astype(np.float32)


def one_hot(command):
    c = int(command)
    if c not in range(1, 7):
        raise ValueError(f'Unexpected navigation command: {c}')
    out = np.zeros(6, dtype=np.float32)
    out[c - 1] = 1
    return out


def terrain_state(matrix):
    """CARLA rotation convention; identical angles to analyze_mine_distribution.py."""
    a = np.asarray(matrix, dtype=np.float64)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('Invalid ego_matrix')
    pitch = np.degrees(np.arctan2(a[2, 0], np.hypot(a[0, 0], a[1, 0])))
    roll = np.degrees(np.arctan2(-a[2, 1], a[2, 2]))
    return np.asarray([a[2, 3], pitch, roll], dtype=np.float64)


def ego_state(m, cfg):
    mean = np.asarray(cfg['EGO_STATE_MEAN'], dtype=np.float64)
    std = np.asarray(cfg['EGO_STATE_STD'], dtype=np.float64)
    speed = (float(m['speed']) - mean[0]) / std[0]
    parts = [one_hot(m['command']), np.asarray([speed], np.float32)]
    if cfg['USE_NEXT_COMMAND']:
        parts.append(one_hot(m['next_command']))
    if cfg['USE_TARGET_POINTS']:
        tp = np.asarray([m['target_point'], m['target_point_next']], dtype=np.float32)
        if tp.shape != (2, 2):
            raise ValueError(f'Expected two local target points of shape (2,2), got {tp.shape}')
        parts.append(tp.reshape(-1) / cfg['TARGET_SCALE'])
    if cfg['USE_TERRAIN_STATE']:
        parts.append((terrain_state(m['ego_matrix']) - mean[1:]) / std[1:])
    out = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite ego state')
    return out


def state_dim(cfg):
    return (7 + 6 * int(cfg['USE_NEXT_COMMAND']) + 4 * int(cfg['USE_TARGET_POINTS'])
            + 3 * int(cfg['USE_TERRAIN_STATE']))


def build_samples(routes, cfg, split):
    # Read each measurement once. Do not pad missing future frames with the last pose.
    samples = []
    accepted = rejected = bad_frames = gaps = duplicate_frames = missing_rgb = 0
    for route in routes:
        if not route_is_valid(route, cfg):
            rejected += 1
            continue
        accepted += 1
        measurements = {}
        paths = {}
        for p in sorted((route / 'measurements').glob('*.json*')):
            stem = p.name.split('.')[0]
            if not p.is_file() or not stem.isdigit() or not p.name.endswith(('.json', '.json.gz')):
                continue
            i = int(stem)
            if i in paths:
                duplicate_frames += 1
            if i not in paths or p.name.endswith('.json.gz'):
                paths[i] = p
        for i, p in sorted(paths.items()):
            try:
                data = read_json(p)
                mat = np.asarray(data['ego_matrix'], dtype=np.float64)
                if mat.shape != (4, 4) or not np.isfinite(mat).all():
                    raise ValueError('Invalid ego_matrix')
                measurements[i] = (mat, data)
            except (OSError, EOFError, ValueError, KeyError, TypeError) as e:
                bad_frames += 1
                if bad_frames <= 5:
                    print(f'Invalid measurement {p}: {e}')
        for i in sorted(measurements):
            if i < cfg['SKIP_FIRST'] or (i - cfg['SKIP_FIRST']) % cfg['FRAME_STRIDE']:
                continue
            ids = range(i, i + cfg['HORIZON'] + 1)
            if not all(j in measurements for j in ids):
                gaps += 1
                continue
            image = route / 'rgb' / f'{i:04}.jpg'
            if not image.is_file():
                missing_rgb += 1
                continue
            try:
                _, labels = future_labels([measurements[j][0] for j in ids], cfg['DT'])
                state = ego_state(measurements[i][1], cfg)
                samples.append((str(image), state, labels))
            except (ValueError, KeyError, TypeError) as e:
                bad_frames += 1
                if bad_frames <= 5:
                    print(f'Invalid sample {image}: {e}')
    print(f'{split}: routes accepted={accepted}, rejected={rejected}, '
          f'bad_frames={bad_frames}, incomplete_windows={gaps}, duplicate_frames={duplicate_frames}, '
          f'missing_rgb={missing_rgb}, samples={len(samples)}', flush=True)
    if not samples:
        raise RuntimeError(f'No {split} samples. Check roots, results filter and measurements.')
    return samples


class SceneDataset(Dataset):
    def __init__(self, samples, cfg):
        self.samples = samples
        self.cfg = cfg

        # 延迟初始化，避免多进程序列化 Lambda 表达式
        self.transform = None
        self.dynamic_preprocess = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        # 在各个 DataLoader Worker 内部独立初始化
        if self.transform is None:
            from simlingo_training.utils.internvl2_utils import (
                build_transform,
                dynamic_preprocess
            )

            self.transform = build_transform(
                self.cfg['IMAGE_SIZE']
            )
            self.dynamic_preprocess = dynamic_preprocess

        image_path, state, labels = self.samples[idx]

        with Image.open(image_path) as im:
            image = im.convert('RGB')

        if self.cfg['CUT_BOTTOM']:
            w, h = image.size
            image = image.crop(
                (0, 0, w, int(h - (h * 4.8) // 16))
            )

        tiles = self.dynamic_preprocess(
            image,
            image_size=self.cfg['IMAGE_SIZE'],
            use_thumbnail=False,
            max_num=self.cfg['NUM_PATCHES']
        )

        if len(tiles) != self.cfg['NUM_PATCHES']:
            raise ValueError(
                f'{image_path}: got {len(tiles)} tiles, '
                f'expected {self.cfg["NUM_PATCHES"]}'
            )

        return (
            torch.stack([self.transform(p) for p in tiles]),
            torch.from_numpy(state),
            torch.from_numpy(labels)
        )


class FrozenVision(nn.Module):
    """Same InternVL2 vision_model + mlp1 used by SimLingo extract_feature()."""
    def __init__(self, cfg):
        super().__init__()
        from transformers import AutoModel
        dtype = torch.bfloat16 if cfg['BF16'] else torch.float32
        self.model = AutoModel.from_pretrained(cfg['MODEL_PATH'], trust_remote_code=True, torch_dtype=dtype,
                                               local_files_only=cfg['LOCAL_FILES_ONLY'])
        self.dim = int(self.model.language_model.config.hidden_size)
        # The language model is not needed for feature extraction or pretraining.
        self.model.language_model = None
        self.model.requires_grad_(False)
        self.model.eval()
        self.dtype = dtype

    @torch.no_grad()
    def forward(self, images):
        b, n, c, h, w = images.shape
        features = self.model.extract_feature(images.reshape(b*n, c, h, w).to(self.dtype))
        if features.ndim != 3 or features.shape[-1] != self.dim:
            raise RuntimeError(f'Unexpected extract_feature shape {features.shape}; expected D={self.dim}')
        return features.reshape(b, -1, self.dim).float()


class SceneEncoder(nn.Module):
    """Trainable part of E; input is frozen visual tokens and CURRENT ego state.
    Output [B,256], halves independently L2-normalized for cosine contrast.
    E and Em share the identical frozen visual backbone; only this head needs EMA.
    """
    def __init__(self, vision_dim, ego_dim, pool='attention'):
        super().__init__()
        self.pool = pool
        if pool not in ('attention', 'max'):
            raise ValueError(pool)
        if pool == 'attention':
            self.attention = nn.Linear(vision_dim, 1)
        self.scene_proj = nn.Sequential(nn.Linear(vision_dim, 256), nn.LayerNorm(256), nn.GELU())
        self.ego_mlp = nn.Sequential(nn.Linear(ego_dim, 128), nn.GELU(), nn.Linear(128, 256))
        self.fusion = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 256))

    def forward(self, visual_tokens, ego):
        if self.pool == 'attention':
            weights = self.attention(visual_tokens).softmax(dim=1)
            pooled = (weights * visual_tokens).sum(dim=1)
        else:
            pooled = visual_tokens.amax(dim=1)
        scene = self.scene_proj(pooled)
        state = self.ego_mlp(ego)
        token = self.fusion(torch.cat((scene, state), dim=-1))
        lat, lon = token.chunk(2, dim=-1)
        return torch.cat((F.normalize(lat, dim=-1), F.normalize(lon, dim=-1)), dim=-1)


class KeyQueue(nn.Module):
    def __init__(self, capacity, horizon):
        super().__init__()
        self.capacity = capacity
        self.register_buffer('keys', torch.zeros(capacity, 256))
        self.register_buffer('labels', torch.zeros(capacity, 2, horizon))
        self.register_buffer('ptr', torch.zeros((), dtype=torch.long))
        self.register_buffer('count', torch.zeros((), dtype=torch.long))

    def contents(self):
        n = int(self.count.item())
        return self.keys[:n], self.labels[:n]

    @torch.no_grad()
    def enqueue(self, keys, labels):
        if keys.shape[0] >= self.capacity:
            keys, labels = keys[-self.capacity:], labels[-self.capacity:]
        n = len(keys)
        p = int(self.ptr.item())
        idx = (torch.arange(n, device=keys.device) + p) % self.capacity
        self.keys[idx] = keys
        self.labels[idx] = labels
        self.ptr.fill_((p + n) % self.capacity)
        self.count.fill_(min(self.capacity, int(self.count.item()) + n))


@torch.no_grad()
def ema_update(online, target, m):
    for q, k in zip(online.parameters(), target.parameters()):
        k.mul_(m).add_(q, alpha=1-m)


@torch.no_grad()
def gather(x):
    if not dist.is_initialized():
        return x
    xs = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(xs, x.contiguous())
    return torch.cat(xs, dim=0)


def label_distance(a, b):
    return torch.cdist(a.float(), b.float(), p=2) / math.sqrt(a.shape[-1])


def space_loss(q, k, yq, yk, threshold, temperature, mode):
    # The matching current-batch momentum key is included, guaranteeing a positive.
    positive = label_distance(yq, yk) < threshold
    valid = positive.any(dim=1) & (~positive).any(dim=1)
    logits = (q.float() @ k.float().T) / temperature
    if valid.any():
        s = logits[valid]
        p = positive[valid]
        log_num = torch.logsumexp(s.masked_fill(~p, -torch.inf), dim=1)
        if mode == 'leapvad':
            log_den = torch.logsumexp(s.masked_fill(p, -torch.inf), dim=1)
        elif mode == 'infonce':
            log_den = torch.logsumexp(s, dim=1)
        else:
            raise ValueError(mode)
        loss_sum = (log_den - log_num).sum()
    else:
        loss_sum = logits.sum() * 0.0
    count = valid.sum().float()
    # DDP averages gradients across ranks; scale by GLOBAL number of valid queries.
    global_count = count.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(global_count)
    world = dist.get_world_size() if dist.is_initialized() else 1
    loss = loss_sum * world / global_count.clamp_min(1)
    return loss, loss_sum.detach(), count.detach(), positive.float().mean().detach()


@torch.no_grad()
def retrieval_metrics(feat, labels, route_ids, threshold, k, name, cross_route=False):
    """Evaluate a fixed validation gallery, optionally excluding the whole anchor route."""
    n, device = len(feat), feat.device
    hit = eligible_hit = error = prevalence = coverage = evaluated = 0.0
    for start in range(0, n, 256):
        end = min(start + 256, n)
        sim = feat[start:end] @ feat.T
        d = label_distance(labels[start:end], labels)
        row = torch.arange(end - start, device=device)
        col = torch.arange(start, end, device=device)
        if cross_route:
            allowed = route_ids[start:end, None] != route_ids[None, :]
        else:
            allowed = torch.ones_like(sim, dtype=torch.bool)
            allowed[row, col] = False
        nc = allowed.sum(1)
        valid = nc >= k
        if not valid.any():
            continue
        sim = sim[valid].masked_fill(~allowed[valid], -torch.inf)
        d = d[valid].masked_fill(~allowed[valid], torch.inf)
        retrieved = d.gather(1, sim.topk(k, dim=1).indices)
        p = d < threshold
        has_pos = p.any(1)
        per = (retrieved < threshold).float().mean(1)
        hit += per.sum().item()
        eligible_hit += per[has_pos].sum().item()
        error += retrieved[:, 0].sum().item()
        prevalence += (p.sum(1).float() / nc[valid]).sum().item()
        coverage += has_pos.sum().item()
        evaluated += valid.sum().item()
    if not evaluated:
        raise ValueError(f'No eligible anchors for {name}; need at least {k} gallery candidates per anchor.')
    return {f'{name}_P@{k}': hit/evaluated,
            f'{name}_P@{k}_eligible': eligible_hit/max(coverage, 1),
            f'{name}_NN_RMS': error/evaluated,
            f'{name}_random_P@{k}': prevalence/evaluated,
            f'{name}_positive_coverage': coverage/evaluated,
            f'{name}_evaluated_anchors': int(evaluated)}


@torch.no_grad()
def validate(vision, encoder, loader, device, cfg):
    encoder.eval()
    zs, ys = [], []
    for images, state, labels in loader:
        f = vision(images.to(device, non_blocking=True))
        z = encoder(f, state.to(device, non_blocking=True))
        zs.append(z.cpu()); ys.append(labels)
    z, y = torch.cat(zs), torch.cat(ys)
    n = len(z)
    k = min(cfg['VAL_TOPK'], n - 1)
    if k < 1:
        raise ValueError('Validation requires at least 2 samples')
    # Validation loader is ordered (shuffle=False), so gallery indices match samples.
    routes = [str(Path(s[0]).parent.parent) for s in loader.dataset.samples]
    _, route_idx = np.unique(routes, return_inverse=True)
    route_ids = torch.as_tensor(route_idx, device=device)
    metrics = {}
    for sp, name, threshold in [(0, 'lat', cfg['LAT_POS_THRESHOLD']), (1, 'lon', cfg['LON_POS_THRESHOLD'])]:
        feat = z[:, sp*128:(sp+1)*128].to(device)
        labels = y[:, sp].to(device)
        metrics.update(retrieval_metrics(feat, labels, route_ids, threshold, k, name))
        if len(set(routes)) > 1:
            metrics.update(retrieval_metrics(feat, labels, route_ids, threshold, k,
                                             name+'_cross_route', cross_route=True))
        elif cfg['VAL_BEST_CROSS_ROUTE']:
            raise ValueError('Cross-route validation requires at least two validation routes.')
    encoder.train()
    return metrics


def loader_for(samples, cfg, sampler=None, train=True):
    workers = cfg['NUM_WORKERS']
    return DataLoader(SceneDataset(samples, cfg), batch_size=cfg['BATCH_SIZE'], sampler=sampler,
                      shuffle=train and sampler is None, drop_last=train, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)


def train_worker(rank, cfg, train_samples, val_samples):
    world = len(cfg['GPUS'])
    torch.cuda.set_device(cfg['GPUS'][rank])
    device = torch.device('cuda', cfg['GPUS'][rank])
    torch.set_num_threads(1)
    seed_all(cfg['SEED'])  # identical initial heads on all ranks
    if world > 1:
        dist.init_process_group('nccl', rank=rank, world_size=world, timeout=timedelta(minutes=60))
    try:
        vision = FrozenVision(cfg).to(device).eval()
        head = SceneEncoder(vision.dim, state_dim(cfg), cfg['POOL']).to(device)
        online = DDP(head, device_ids=[device.index]) if world > 1 else head
        momentum = copy.deepcopy(head).requires_grad_(False).eval()
        queue = KeyQueue(cfg['QUEUE_SIZE'], cfg['HORIZON']).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=cfg['LR'], weight_decay=cfg['WEIGHT_DECAY'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['EPOCHS'])
        first_epoch, best = 0, -float('inf')
        if cfg['RESUME']:
            ckpt = torch.load(cfg['RESUME'], map_location='cpu')
            for key in ('MODEL_PATH', 'HORIZON', 'DT', 'QUEUE_SIZE', 'POOL', 'USE_TARGET_POINTS',
                        'USE_NEXT_COMMAND', 'USE_TERRAIN_STATE', 'EGO_STATE_MEAN', 'EGO_STATE_STD',
                        'TARGET_SCALE', 'LAT_POS_THRESHOLD', 'LON_POS_THRESHOLD', 'LOSS_MODE',
                        'VAL_BEST_CROSS_ROUTE', 'VAL_TOPK', 'VAL_MAX_SAMPLES', 'TEMPERATURE',
                        'LAT_WEIGHT', 'LON_WEIGHT', 'MOMENTUM'):
                if cfg[key] != ckpt['cfg'].get(key):
                    raise ValueError(f'Incompatible resume config {key}')
            head.load_state_dict(ckpt['encoder']); momentum.load_state_dict(ckpt['momentum'])
            queue.load_state_dict(ckpt['queue']); opt.load_state_dict(ckpt['optimizer'])
            sched.load_state_dict(ckpt['scheduler']); first_epoch = ckpt['epoch'] + 1; best = ckpt['best']
        # Different loader randomness per rank, after synchronized head initialization.
        seed_all(cfg['SEED'] + rank)
        dataset = SceneDataset(train_samples, cfg)
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                     seed=cfg['SEED'], drop_last=True) if world > 1 else None
        workers = cfg['NUM_WORKERS']
        loader = DataLoader(dataset, batch_size=cfg['BATCH_SIZE'], sampler=sampler, shuffle=sampler is None,
                            drop_last=True, num_workers=workers, pin_memory=True,
                            persistent_workers=workers > 0)
        if not len(loader):
            raise RuntimeError('Not enough samples for one global batch; reduce BATCH_SIZE or GPUS.')
        val_loader = loader_for(val_samples, cfg, train=False) if rank == 0 else None
        out = Path(cfg['OUTPUT_DIR'])
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            print(f'Vision/LLM dim={vision.dim}, ego_dim={state_dim(cfg)}, '
                  f'Scene Token=256, global batch={world*cfg["BATCH_SIZE"]}', flush=True)
        for epoch in range(first_epoch, cfg['EPOCHS']):
            if sampler is not None:
                sampler.set_epoch(epoch)
            head.train()
            totals = torch.zeros(6, device=device)
            for step, (images, state, labels) in enumerate(loader, 1):
                images = images.to(device, non_blocking=True)
                state = state.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                f = vision(images)  # frozen, shared by E and Em; compute exactly once
                q = online(f, state)
                with torch.no_grad():
                    ema_update(head, momentum, cfg['MOMENTUM'])
                    k = gather(momentum(f, state))
                    kl = gather(labels)
                    oldk, oldl = queue.contents()
                    keys, key_labels = torch.cat((k, oldk), 0), torch.cat((kl, oldl), 0)
                l_lat, s_lat, n_lat, p_lat = space_loss(q[:, :128], keys[:, :128], labels[:, 0], key_labels[:, 0],
                    cfg['LAT_POS_THRESHOLD'], cfg['TEMPERATURE'], cfg['LOSS_MODE'])
                l_lon, s_lon, n_lon, p_lon = space_loss(q[:, 128:], keys[:, 128:], labels[:, 1], key_labels[:, 1],
                    cfg['LON_POS_THRESHOLD'], cfg['TEMPERATURE'], cfg['LOSS_MODE'])
                loss = cfg['LAT_WEIGHT']*l_lat + cfg['LON_WEIGHT']*l_lon
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                queue.enqueue(k, kl)  # identical global FIFO on each rank; feature/label pairing preserved
                totals += torch.stack((s_lat, n_lat, s_lon, n_lon, p_lat, p_lon))
                if step % cfg['LOG_EVERY'] == 0 and rank == 0:
                    print(f'Epoch {epoch+1} step {step}/{len(loader)} '
                          f'local_lat={s_lat.item()/max(n_lat.item(),1):.4f} '
                          f'local_lon={s_lon.item()/max(n_lon.item(),1):.4f} '
                          f'pos_ratio={p_lat.item():.3f}/{p_lon.item():.3f} queue={queue.count.item()}', flush=True)
            if world > 1:
                dist.all_reduce(totals)
            sched.step()
            if rank == 0:
                metrics = validate(vision, head, val_loader, device, cfg)
                lat = totals[0].item()/max(totals[1].item(),1)
                lon = totals[2].item()/max(totals[3].item(),1)
                valid_lat = totals[1].item()/(len(loader)*world*cfg['BATCH_SIZE'])
                valid_lon = totals[3].item()/(len(loader)*world*cfg['BATCH_SIZE'])
                k = min(cfg['VAL_TOPK'], len(val_samples)-1)
                suffix = '_cross_route' if cfg['VAL_BEST_CROSS_ROUTE'] else ''
                score = (metrics[f'lat{suffix}_P@{k}'] + metrics[f'lon{suffix}_P@{k}']) / 2
                improved = score > best
                best = max(best, score)
                record = dict(epoch=epoch+1, lat_loss=lat, lon_loss=lon, valid_lat=valid_lat,
                              valid_lon=valid_lon, lat_positive_ratio=totals[4].item()/(world*len(loader)),
                              lon_positive_ratio=totals[5].item()/(world*len(loader)), selection_score=score, **metrics)
                print(json.dumps(record, ensure_ascii=False), flush=True)
                with open(out/'metrics.jsonl', 'a', encoding='utf-8') as f_log:
                    f_log.write(json.dumps(record)+'\n')
                ckpt = dict(epoch=epoch, best=best, cfg=cfg, vision_dim=vision.dim,
                            ego_dim=state_dim(cfg), encoder=head.state_dict(), momentum=momentum.state_dict(),
                            queue=queue.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict())
                torch.save(ckpt, out/'last.tmp'); os.replace(out/'last.tmp', out/'last.pt')
                if improved:
                    torch.save(dict(encoder=head.state_dict(), cfg=cfg, vision_dim=vision.dim,
                                    ego_dim=state_dim(cfg), metrics=metrics), out/'best_encoder.tmp')
                    os.replace(out/'best_encoder.tmp', out/'best_encoder.pt')
            if world > 1:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    cfg = CFG.copy()
    if not cfg['GPUS'] or len(set(cfg['GPUS'])) != len(cfg['GPUS']):
        raise ValueError('GPUS must be nonempty and unique')
    if not torch.cuda.is_available() or max(cfg['GPUS']) >= torch.cuda.device_count():
        raise RuntimeError(f'Configured GPUs {cfg["GPUS"]}; visible GPUs={torch.cuda.device_count()}')
    if min(cfg['GPUS']) < 0 or cfg['HORIZON'] < 1 or cfg['DT'] <= 0 or cfg['QUEUE_SIZE'] < 1 or cfg['FRAME_STRIDE'] < 1:
        raise ValueError('Invalid configuration')
    if min(cfg['LAT_POS_THRESHOLD'], cfg['LON_POS_THRESHOLD'], cfg['TEMPERATURE']) <= 0:
        raise ValueError('Thresholds and temperature must be positive')
    if cfg['LOSS_MODE'] not in ('leapvad', 'infonce'):
        raise ValueError('Invalid LOSS_MODE')
    mean, std = np.asarray(cfg['EGO_STATE_MEAN']), np.asarray(cfg['EGO_STATE_STD'])
    if mean.shape != (4,) or std.shape != (4,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('EGO_STATE_MEAN/STD require four finite values and positive std.')
    if cfg['TARGET_SCALE'] <= 0 or cfg['VAL_TOPK'] < 1:
        raise ValueError('Invalid target scale or VAL_TOPK')
    if cfg['LOCAL_FILES_ONLY'] and not Path(cfg['MODEL_PATH']).is_dir():
        raise FileNotFoundError(f'Model directory not found: {cfg["MODEL_PATH"]}')
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ['MASTER_PORT'] = cfg['MASTER_PORT']
    train_routes, val_routes = route_split(cfg)
    train_samples = build_samples(train_routes, cfg, 'train')
    val_samples = build_samples(val_routes, cfg, 'val')
    if cfg['VAL_MAX_SAMPLES'] > 0 and len(val_samples) > cfg['VAL_MAX_SAMPLES']:
        idx = np.random.default_rng(cfg['SEED']).choice(len(val_samples), cfg['VAL_MAX_SAMPLES'], replace=False)
        val_samples = [val_samples[i] for i in sorted(idx)]
    if len(val_samples) < 2:
        raise RuntimeError('Need at least two validation samples.')
    if len(cfg['GPUS']) == 1:
        train_worker(0, cfg, train_samples, val_samples)
    else:
        mp.spawn(train_worker, args=(cfg, train_samples, val_samples), nprocs=len(cfg['GPUS']), join=True)


if __name__ == '__main__':
    main()
