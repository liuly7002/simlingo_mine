#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate four feature baselines on the same Mine Scene Encoder validation set.
Place beside the *working* train_scene_encoder.py. No training, no CLI arguments.
Python 3.8 compatible. Uses local model/checkpoint only; does not overwrite weights.
"""
import csv
import inspect
import json
import random
import sys
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ============================= CONFIG =============================
PROJECT_ROOT = Path('/media/kemove/8T/ll/2/simlingo_mine')
VAL_ROOT = Path('/media/kemove/8T/ll/2/datasets/val')
MODEL_PATH = Path('/media/kemove/8T/ll/2/InternVL2-1B')
CHECKPOINT = Path('/media/kemove/8T/ll/2/outputs/scene_encoder/best_encoder.pt')
OUTPUT_DIR = Path('/media/kemove/8T/ll/2/outputs/scene_encoder/evaluation')
GPU = 0                         # One GPU is sufficient. No DDP.
BATCH_SIZE = 8
NUM_WORKERS = 0                 # Avoid spawn/lambda issues; can set 4 on fixed dataset.
MAX_EVAL_SAMPLES = 0            # 0 = all 6980 valid frames; 2048 = smaller experiment.
EXPECTED_VAL_SAMPLES = 6980     # Set None for a deliberately different data split.
TSNE_MAX_SAMPLES = 2048         # Same subset in every panel; 0 = all evaluated frames.
TSNE_PERPLEXITY = 30
TSNE_ITERATIONS = 1000
SEED = 9876
RANDOM_ENCODER_SEED = 2026
QUERY_CHUNK = 128
RETRIEVAL_K = (1, 5)
HARD_VISUAL_TOPK = 50           # Cross-route top-50 using frozen visual baseline only.
HARD_MIN_VISUAL_COSINE = None  # Optional fixed floor, e.g. 0.9; default is relative top-K.
STRONG_NEGATIVE_FACTOR = 2.0    # Extra analysis: label RMS >= 2 * training threshold.
EXAMPLE_COUNT = 30              # Examples per behavior space for visual inspection.
SAVE_FEATURES = True
SAVE_SVG = True
# ==================================================================

METHODS = ('visual', 'ego', 'random_encoder', 'ours')
NAMES = {'visual': 'Frozen visual', 'ego': 'Ego state only',
         'random_encoder': 'Untrained encoder', 'ours': 'Ours (pretrained)'}
SPACES = ('lat', 'lon')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    # Only load your own trusted training checkpoint. Older PyTorch has no weights_only.
    kwargs = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only'] = False
    return torch.load(str(path), **kwargs)


def model_state_from_checkpoint(ckpt, model):
    """Accept plain state_dict or common checkpoint containers. Strict key/shape match.
    Never silently load EMA instead of the online encoder or partially load weights.
    """
    expected = model.state_dict()
    def exact_match(candidate):
        if not isinstance(candidate, Mapping):
            return None
        if not candidate or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in candidate.items()):
            return None
        for prefix in ('', 'module.', '_orig_mod.', 'encoder.', 'module.encoder.', 'model.'):
            if prefix and not all(k.startswith(prefix) for k in candidate):
                continue
            d = {k[len(prefix):]: v for k, v in candidate.items()}
            if d.keys() == expected.keys() and all(d[k].shape == expected[k].shape for k in expected):
                return d
        return None
    direct = exact_match(ckpt)
    if direct is not None:
        return direct, 'root'
    # Prefer explicitly named online encoder. Do not search arbitrary EMA entries.
    preferred = ('encoder', 'encoder_state_dict', 'scene_encoder', 'online_encoder',
                 'encoder_state', 'model_state_dict', 'state_dict', 'model', 'net', 'E', 'online')
    if isinstance(ckpt, Mapping):
        for key in preferred:
            d = exact_match(ckpt.get(key))
            if d is not None:
                return d, key
        # Some wrappers contain the online encoder one level deeper.
        for key in ('model', 'state_dict', 'checkpoint', 'model_state_dict'):
            parent = ckpt.get(key)
            if isinstance(parent, Mapping):
                for sub in preferred:
                    d = exact_match(parent.get(sub))
                    if d is not None:
                        return d, key + '.' + sub
    keys = list(ckpt.keys())[:30] if isinstance(ckpt, Mapping) else type(ckpt).__name__
    raise RuntimeError('No exact online encoder state_dict found. Checkpoint keys: {}. '
                       'Expected model keys: {}. Do not use strict=False.'.format(keys, list(expected)[:12]))


def load_config(train, ckpt):
    cfg = dict(train.CFG)
    config_source = 'local train_scene_encoder.CFG'
    if isinstance(ckpt, Mapping):
        for key in ('cfg', 'config'):
            if isinstance(ckpt.get(key), Mapping):
                cfg.update(ckpt[key]); config_source = 'checkpoint.' + key; break
    cfg['MODEL_PATH'] = str(MODEL_PATH)
    cfg['LOCAL_FILES_ONLY'] = True
    cfg['VAL_ROOTS'] = [str(VAL_ROOT)]
    cfg['NUM_WORKERS'] = NUM_WORKERS
    cfg['BATCH_SIZE'] = BATCH_SIZE
    if cfg['HORIZON'] != 10 or not np.isclose(cfg['DT'], .25):
        raise ValueError('Expected the trained 10-step / 0.25 s trajectory configuration.')
    thresholds = [float(cfg['LAT_POS_THRESHOLD']), float(cfg['LON_POS_THRESHOLD'])]
    if not np.allclose(thresholds, [.2, 1.]):
        raise ValueError('Expected trained thresholds 0.2 m and 1.0 m/s; found {}'.format(thresholds))
    if train.state_dim(cfg) != 20:
        raise ValueError('Expected 20-dimensional ego state from the trained model.')
    print('Configuration:', config_source, 'thresholds:', thresholds, flush=True)
    return cfg, config_source


def choose_indices(n, maximum, seed):
    if not maximum or maximum >= n:
        return np.arange(n)
    return np.sort(np.random.RandomState(seed).choice(n, maximum, replace=False))


def create_encoder(train, dim, cfg):
    # Reuse the exact architecture and its own pooling option, if explicitly exposed.
    kwargs = {}
    params = inspect.signature(train.SceneEncoder).parameters
    for name in ('pool', 'pool_mode', 'pool_type', 'pooling'):
        if name in params:
            kwargs[name] = cfg['POOL']; break
    if not kwargs and cfg.get('POOL', 'attention') != 'attention':
        raise ValueError('Non-default pooling requires matching SceneEncoder constructor.')
    return train.SceneEncoder(dim, train.state_dim(cfg), **kwargs)


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite embedding')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError('Zero-norm embedding; cosine similarity is undefined')
    return x / norms


@torch.no_grad()
def extract(train, cfg, ckpt, samples, device):
    dataset = train.SceneDataset(samples, cfg)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
                        num_workers=NUM_WORKERS, pin_memory=device.type == 'cuda')
    vision = train.FrozenVision(cfg).to(device).eval()
    random_net = ours = None
    storage = {m: [] for m in METHODS}
    labels = []
    checkpoint_source = None
    for i, (images, state, target) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        state = state.to(device, non_blocking=True).float()
        visual = vision(images)
        if visual.ndim != 3 or visual.shape[-1] != 896:
            raise ValueError('Expected FrozenVision tokens [B,N,896], got {}'.format(tuple(visual.shape)))
        if random_net is None:
            seed_everything(RANDOM_ENCODER_SEED)
            random_net = create_encoder(train, visual.shape[-1], cfg).to(device).eval()
            ours = create_encoder(train, visual.shape[-1], cfg).to(device).eval()
            sd, checkpoint_source = model_state_from_checkpoint(ckpt, ours)
            ours.load_state_dict(sd, strict=True)
            print('Loaded online encoder strictly:', checkpoint_source, flush=True)
        # Raw InternVL2 projected visual tokens, mean pooled WITHOUT trainable weights.
        storage['visual'].append(visual.float().mean(dim=1).cpu().numpy())
        # Raw 20D state uses exactly the training normalization; no fitted transform.
        storage['ego'].append(state.cpu().numpy())
        storage['random_encoder'].append(random_net(visual, state).float().cpu().numpy())
        storage['ours'].append(ours(visual, state).float().cpu().numpy())
        labels.append(target.cpu().numpy())
        if i == 1 or i % 50 == 0 or i == len(loader):
            print('Extract: {}/{} batches'.format(i, len(loader)), flush=True)
    if not labels:
        raise RuntimeError('Empty dataset')
    f = {k: np.concatenate(v, axis=0) for k, v in storage.items()}
    y = np.concatenate(labels, axis=0).astype(np.float32)
    n = len(samples)
    if y.shape != (n, 2, cfg['HORIZON']) or not np.isfinite(y).all():
        raise ValueError('Unexpected labels shape or nonfinite labels: {}'.format(y.shape))
    for method, dim in zip(METHODS, (896, 20, 256, 256)):
        if f[method].shape != (n, dim):
            raise ValueError('{}: expected [{},{}], got {}'.format(method, n, dim, f[method].shape))
    del vision, random_net, ours
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return f, y, checkpoint_source


def space_features(f, method, sp):
    # Baselines have no behavior-specific heads; reuse the whole feature for both tasks.
    z = f[method]
    if method in ('random_encoder', 'ours'):
        z = z[:, 128*sp:128*(sp+1)]
    return normalize(z)


def label_rms(a, b):
    # a=[B,T], b=[N,T]; direct difference avoids cancellation near zero.
    return ((a[:, None, :] - b[None, :, :]).square().mean(dim=-1)).sqrt()


@torch.no_grad()
def cross_route_retrieval(z, y, routes, threshold, device):
    """Same P@5 / NN_RMS definitions as training validation, plus P@1."""
    feat = torch.as_tensor(z, device=device)
    lab = torch.as_tensor(y, device=device)
    rid = torch.as_tensor(routes, device=device)
    kmax = max(RETRIEVAL_K)
    n = len(z)
    count = 0; coverage = 0; nn_error = 0.; random_p = 0.
    hits = {k: 0. for k in RETRIEVAL_K}
    eligible_hits = dict(hits)
    for start in range(0, n, QUERY_CHUNK):
        end = min(n, start+QUERY_CHUNK)
        allowed = rid[start:end, None] != rid[None, :]
        nc = allowed.sum(dim=1)
        valid = nc >= kmax
        if not valid.any():
            continue
        allowed = allowed[valid]
        dist = label_rms(lab[start:end][valid], lab).masked_fill(~allowed, float('inf'))
        sim = (feat[start:end][valid] @ feat.T).masked_fill(~allowed, -float('inf'))
        top = sim.topk(kmax, dim=1).indices
        retrieved = dist.gather(1, top)
        positive = dist < threshold
        has_pos = positive.any(dim=1)
        count += int(valid.sum().item()); coverage += int(has_pos.sum().item())
        nn_error += float(retrieved[:, 0].sum().item())
        random_p += float((positive.sum(1).float()/nc[valid]).sum().item())
        for k in RETRIEVAL_K:
            per = (retrieved[:, :k] < threshold).float().mean(1)
            hits[k] += float(per.sum().item())
            eligible_hits[k] += float(per[has_pos].sum().item())
    if not count:
        raise ValueError('No cross-route anchor has enough candidates')
    r = {'evaluated_anchors': count, 'positive_coverage': coverage/count,
         'random_P@5': random_p/count, 'NN_RMS': nn_error/count}
    for k in RETRIEVAL_K:
        r['P@{}'.format(k)] = hits[k]/count
        r['P@{}_eligible'.format(k)] = eligible_hits[k]/coverage if coverage else None
    return r


@torch.no_grad()
def visual_candidates(visual, routes, device):
    """One fixed candidate set mined BEFORE evaluating any learned feature."""
    feat = torch.as_tensor(normalize(visual), device=device)
    rid = torch.as_tensor(routes, device=device)
    k = min(HARD_VISUAL_TOPK, len(visual)-1)
    if k < max(RETRIEVAL_K):
        raise ValueError('Too few samples for hard-pair evaluation')
    indices = []; scores = []
    for start in range(0, len(feat), QUERY_CHUNK):
        sim = feat[start:start+QUERY_CHUNK] @ feat.T
        allowed = rid[start:start+QUERY_CHUNK, None] != rid[None, :]
        sim = sim.masked_fill(~allowed, -float('inf'))
        s, idx = sim.topk(k, dim=1)
        indices.append(idx.cpu().numpy()); scores.append(s.cpu().numpy())
    idx = np.concatenate(indices); s = np.concatenate(scores)
    valid = np.isfinite(s)
    if HARD_MIN_VISUAL_COSINE is not None:
        valid &= s >= HARD_MIN_VISUAL_COSINE
    if not valid.any():
        raise ValueError('No visual candidates; lower HARD_MIN_VISUAL_COSINE')
    return idx, s, valid


def describe(x):
    x = np.asarray(x)
    if not x.size:
        return {'n': 0, 'mean': None, 'p05': None, 'p50': None, 'p95': None}
    return {'n': int(x.size), 'mean': float(x.mean()),
            'p05': float(np.percentile(x, 5)), 'p50': float(np.percentile(x, 50)),
            'p95': float(np.percentile(x, 95))}


def hard_label_masks(y, idx, valid, threshold):
    d = np.sqrt(np.mean((y[:, None, :] - y[idx])**2, axis=-1))
    pos = valid & (d < threshold)
    neg = valid & (d >= threshold)
    strong = valid & (d >= STRONG_NEGATIVE_FACTOR*threshold)
    return d, pos, neg, strong


def within_anchor_auc(scores, pos, neg):
    """Macro AUC = per-anchor probability positive outranks negative, ties = 0.5.
    Only anchors containing both categories are eligible. No global cosine calibration.
    """
    result = []
    for start in range(0, len(scores), QUERY_CHUNK):
        s = scores[start:start+QUERY_CHUNK]
        p = pos[start:start+QUERY_CHUNK]; n = neg[start:start+QUERY_CHUNK]
        counts = p.sum(1)*n.sum(1)
        ok = counts > 0
        if not np.any(ok):
            continue
        mask = p[ok, :, None] & n[ok, None, :]
        a = s[ok, :, None]; b = s[ok, None, :]
        # Float32 tolerance treats tiny dot-product roundoff as ties.
        better = a > b + 1e-6
        tie = np.abs(a-b) <= 1e-6
        wins = (better & mask).sum((1, 2)) + .5*(tie & mask).sum((1, 2))
        result.extend((wins/counts[ok]).tolist())
    return (float(np.mean(result)) if result else None), len(result)


def hard_metrics(z, idx, valid, pos, neg, strong, distance):
    # Chunked cosine of the fixed candidate pairs; no N*N*D tensor.
    scores = np.empty(idx.shape, dtype=np.float32)
    for start in range(0, len(z), QUERY_CHUNK):
        end = min(start+QUERY_CHUNK, len(z))
        scores[start:end] = np.einsum('bd,bkd->bk', z[start:end], z[idx[start:end]])
    auc, n_auc = within_anchor_auc(scores, pos, neg)
    auc_strong, n_strong = within_anchor_auc(scores, pos, strong)
    k = max(RETRIEVAL_K)
    ok = valid.sum(1) >= k
    result = {'hard_AUC': auc, 'hard_AUC_anchors': n_auc,
              'strong_negative_AUC': auc_strong, 'strong_AUC_anchors': n_strong,
              'hard_positive_cosine_mean': float(scores[pos].mean()) if pos.any() else None,
              'hard_negative_cosine_mean': float(scores[neg].mean()) if neg.any() else None,
              'hard_eval_anchors': int(ok.sum()), 'hard_P@5': None,
              'hard_random_P@5': None, 'hard_NN_RMS': None,
              'hard_negative_top5_ratio': None}
    if ok.any():
        top = np.argsort(-np.where(valid[ok], scores[ok], -np.inf), axis=1, kind='stable')[:, :k]
        p5 = np.take_along_axis(pos[ok], top, axis=1)
        result.update({'hard_P@5': float(p5.mean()),
                       'hard_random_P@5': float((pos[ok].sum(1)/valid[ok].sum(1)).mean()),
                       'hard_NN_RMS': float(np.take_along_axis(distance[ok], top[:, :1], axis=1).mean()),
                       'hard_negative_top5_ratio': float(1-p5.mean())})
    return result, scores


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def save_figure(fig, path):
    fig.savefig(str(path)+'.png', dpi=300, bbox_inches='tight', facecolor='white')
    if SAVE_SVG:
        fig.savefig(str(path)+'.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def tsne_embedding(x):
    n, dim = x.shape
    if n < 4:
        raise ValueError('t-SNE needs at least four samples')
    if dim > 50:
        x = PCA(n_components=min(50, n-1, dim), random_state=SEED).fit_transform(x)
    # Compatible with old scikit-learn/Python 3.8 and modern versions.
    kwargs = dict(n_components=2, perplexity=min(TSNE_PERPLEXITY, (n-1)/3),
                  init='pca', learning_rate=200., random_state=SEED, metric='euclidean')
    key = 'max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
    kwargs[key] = TSNE_ITERATIONS
    return TSNE(**kwargs).fit_transform(x)


def plot_tsne(f, y, out):
    ids = choose_indices(len(y), TSNE_MAX_SAMPLES, SEED+17)
    coords = {}
    for method in METHODS:
        for sp in range(2):
            if method in ('visual', 'ego') and sp == 1:
                coords[(method, sp)] = coords[(method, 0)]
                continue
            print('t-SNE:', method, SPACES[sp], flush=True)
            coords[(method, sp)] = tsne_embedding(space_features(f, method, sp)[ids])
    colors = [y[ids, 0, -1], y[ids, 1].mean(1)]
    latlim = max(float(np.percentile(np.abs(colors[0]), 98)), 1e-6)
    lo, hi = map(float, np.percentile(colors[1], [2, 98])); hi = max(hi, lo+1e-6)
    norms = [TwoSlopeNorm(vmin=-latlim, vcenter=0., vmax=latlim), Normalize(vmin=lo, vmax=hi, clip=True)]
    cmaps = ['coolwarm', 'viridis']
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.7), constrained_layout=True)
    for sp in range(2):
        for j, method in enumerate(METHODS):
            ax = axes[sp, j]; z = coords[(method, sp)]
            value = np.clip(colors[sp], norms[sp].vmin, norms[sp].vmax)
            m = ax.scatter(z[:,0], z[:,1], c=value, cmap=cmaps[sp], norm=norms[sp], s=5, alpha=.8, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect('equal', adjustable='datalim')
            for spine in ax.spines.values(): spine.set_color('#bbbbbb')
            if sp == 0: ax.set_title(NAMES[method], fontsize=11)
            if j == 0: ax.set_ylabel(('Lateral space', 'Longitudinal space')[sp], fontsize=11)
        fig.colorbar(m, ax=list(axes[sp]), shrink=.8, extend='both',
                     label=('Endpoint lateral displacement (m)', 'Mean future speed (m/s)')[sp])
    save_figure(fig, out/'tsne_comparison')
    np.savez_compressed(out/'tsne_coordinates.npz', sample_indices=ids, lateral_color=colors[0],
                        longitudinal_color=colors[1], **{m+'_'+SPACES[s]:z for (m,s),z in coords.items()})
    return {'n': len(ids), 'lateral_color_limits_m': [-latlim, latlim],
            'longitudinal_color_limits_mps': [lo, hi], 'perplexity': min(TSNE_PERPLEXITY, (len(ids)-1)/3),
            'note': 'Independent t-SNE fits; axes are not comparable. Same points/color scale per row.'}


def plot_metrics(rows, hard_rows, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (metric, title, source) in zip(axes.ravel(), [
        ('P@5','Cross-route Precision@5',rows), ('NN_RMS','Cross-route nearest-neighbor RMS',rows),
        ('hard_AUC','Hard-pair ranking AUC',hard_rows), ('hard_P@5','Precision@5 in visual top-K',hard_rows)]):
        x = np.arange(4)
        if metric == 'NN_RMS':
            # Different physical units: show ratios to visual baseline, not raw mixed units.
            ax.set_title(title+' / visual baseline')
        else:
            ax.set_title(title)
        for sp, color, shift in [('lat','#3974ad',-.18),('lon','#d68d43',.18)]:
            vals = [next(r[metric] for r in source if r['method']==m and r['space']==sp) for m in METHODS]
            if metric == 'NN_RMS':
                base = vals[0]; vals = [v/base if base else np.nan for v in vals]
            ax.bar(x+shift, [np.nan if v is None else v for v in vals], .34, label=sp, color=color)
        if metric == 'hard_AUC': ax.axhline(.5, color='gray', linestyle='--', linewidth=1)
        if metric == 'NN_RMS': ax.axhline(1, color='gray', linestyle='--', linewidth=1)
        else: ax.set_ylim(0,1)
        ax.set_xticks(x); ax.set_xticklabels(['Visual','Ego','Untrained','Ours']); ax.legend(); ax.grid(axis='y',alpha=.2)
    save_figure(fig, out/'quantitative_comparison')


def examples_for_space(paths, idx, visual_scores, pos, neg, distances, method_scores, sp):
    # For inspection only: most visually similar negative per anchor, paired with
    # the positive whose visual similarity is closest. No learned feature used to select.
    examples = []
    for a in range(len(paths)):
        pn = np.flatnonzero(neg[a]); pp = np.flatnonzero(pos[a])
        if not len(pn) or not len(pp): continue
        j = pn[np.argmax(visual_scores[a,pn])]
        k = pp[np.argmin(np.abs(visual_scores[a,pp]-visual_scores[a,j]))]
        row = {'space':sp, 'anchor':paths[a], 'positive':paths[idx[a,k]], 'negative':paths[idx[a,j]],
               'positive_RMS':float(distances[a,k]), 'negative_RMS':float(distances[a,j]),
               'visual_positive_cosine':float(visual_scores[a,k]), 'visual_negative_cosine':float(visual_scores[a,j])}
        for method, s in method_scores.items():
            row[method+'_positive_cosine']=float(s[a,k]); row[method+'_negative_cosine']=float(s[a,j])
            row[method+'_margin']=float(s[a,k]-s[a,j])
        examples.append(row)
    return sorted(examples, key=lambda r:r['visual_negative_cosine'], reverse=True)[:EXAMPLE_COUNT]


def evaluate(f, y, paths, routes, thresholds, device, out):
    idx, vs, valid = visual_candidates(f['visual'], routes, device)
    info = {'visual_candidate_cosine':describe(vs[valid]), 'candidate_count_per_anchor':describe(valid.sum(1)),
            'visual_topk':HARD_VISUAL_TOPK,'min_visual_cosine':HARD_MIN_VISUAL_COSINE,
            'strong_negative_factor':STRONG_NEGATIVE_FACTOR, 'spaces':{}}
    retrieval_rows=[]; hard_rows=[]; examples=[]
    for sp, name in enumerate(SPACES):
        d,p,n,strong=hard_label_masks(y[:,sp], idx, valid, thresholds[sp])
        info['spaces'][name]={'positive_pairs':int(p.sum()),'negative_pairs':int(n.sum()),
            'strong_negative_pairs':int(strong.sum()), 'anchors_with_both':int((p.any(1)&n.any(1)).sum()),
            'anchors_with_both_strong':int((p.any(1)&strong.any(1)).sum()),
            'positive_visual_cosine':describe(vs[p]),'negative_visual_cosine':describe(vs[n]),
            'negative_RMS':describe(d[n])}
        method_scores={}
        for method in METHODS:
            z=space_features(f,method,sp)
            r=cross_route_retrieval(z,y[:,sp],routes,thresholds[sp],device)
            h,s=hard_metrics(z,idx,valid,p,n,strong,d)
            retrieval_rows.append(dict(method=method,space=name,threshold=thresholds[sp],**r))
            hard_rows.append(dict(method=method,space=name,threshold=thresholds[sp],**h))
            method_scores[method]=s
            print('{} / {}: P@5={:.4f}, NN_RMS={:.4f}, hard_AUC={}'.format(method,name,r['P@5'],r['NN_RMS'],h['hard_AUC']),flush=True)
        examples.extend(examples_for_space(paths,idx,vs,p,n,d,method_scores,name))
    write_csv(out/'cross_route_retrieval.csv', retrieval_rows)
    write_csv(out/'hard_negative_metrics.csv', hard_rows)
    write_csv(out/'hard_negative_examples.csv', examples)
    plot_metrics(retrieval_rows,hard_rows,out)
    return retrieval_rows,hard_rows,info


def main():
    if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0,str(PROJECT_ROOT))
    # Keep the sibling training script first; it includes the user's latest fixes.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import train_scene_encoder as train
    print('Training implementation:', train.__file__, flush=True)
    seed_everything(SEED)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required for real feature extraction')
    device=torch.device('cuda:{}'.format(GPU)); torch.cuda.set_device(device)
    out=Path(OUTPUT_DIR); out.mkdir(parents=True,exist_ok=True)
    ckpt=read_checkpoint(CHECKPOINT); cfg,cfg_source=load_config(train,ckpt)
    if not VAL_ROOT.is_dir(): raise FileNotFoundError(str(VAL_ROOT))
    routes=sorted(p for p in VAL_ROOT.iterdir() if p.is_dir() and (p/'measurements').is_dir() and (p/'rgb').is_dir())
    samples=train.build_samples(routes,cfg,'val_eval')
    total=len(samples)
    if EXPECTED_VAL_SAMPLES is not None and total != EXPECTED_VAL_SAMPLES:
        raise ValueError('Expected {} valid samples, got {}. Check data/config before comparing.'.format(EXPECTED_VAL_SAMPLES,total))
    ids=choose_indices(total,MAX_EVAL_SAMPLES,SEED)
    samples=[samples[int(i)] for i in ids]
    paths=[str(s[0]) for s in samples]
    if len(set(paths))!=len(paths): raise ValueError('Duplicate image paths in evaluation set')
    route_names=[str(Path(p).parent.parent.resolve()) for p in paths]
    unique,rid=np.unique(route_names,return_inverse=True)
    if len(unique)<2: raise ValueError('Cross-route evaluation requires at least 2 routes')
    print('Evaluation: {} / {} frames, {} routes'.format(len(samples),total,len(unique)),flush=True)
    f,y,checkpoint_source=extract(train,cfg,ckpt,samples,device)
    # Verify data order and the original 10-step GT are untouched by extraction.
    np.testing.assert_allclose(y,np.stack([s[2] for s in samples]),rtol=1e-6,atol=1e-6)
    thresholds=[float(cfg['LAT_POS_THRESHOLD']),float(cfg['LON_POS_THRESHOLD'])]
    if SAVE_FEATURES:
        np.savez_compressed(out/'features.npz',**f,labels=y,paths=np.asarray(paths),route_ids=rid,sample_indices=ids)
    write_csv(out/'evaluation_samples.csv',[dict(index=i,image=p,route=route_names[i],endpoint_y_m=float(y[i,0,-1]),mean_speed_mps=float(y[i,1].mean())) for i,p in enumerate(paths)])
    retrieval,hard,info=evaluate(f,y,paths,rid,thresholds,device,out)
    meta={'checkpoint':str(CHECKPOINT),'checkpoint_state_key':checkpoint_source,'config_source':cfg_source,
          'checkpoint_epoch':int(ckpt['epoch']) if isinstance(ckpt,Mapping) and 'epoch' in ckpt else None,
          'model_path':str(MODEL_PATH),'val_root':str(VAL_ROOT),'valid_samples_total':total,
          'evaluated_samples':len(samples),'routes':len(unique),'thresholds':dict(zip(SPACES,thresholds)),
          'seed':SEED,'random_encoder_seed':RANDOM_ENCODER_SEED,'methods':NAMES,
          'retrieval':retrieval,'hard_metrics':hard,'hard_mining':info,
          'note':'Validation set used for checkpoint selection, not an independent final test. Baselines use fixed features and no extra training.'}
    # Save quantitative results before t-SNE so a visualization failure does not lose them.
    with (out/'evaluation_summary.json').open('w',encoding='utf-8') as fp: json.dump(meta,fp,indent=2,allow_nan=False)
    meta['tsne']=plot_tsne(f,y,out)
    with (out/'evaluation_summary.json').open('w',encoding='utf-8') as fp: json.dump(meta,fp,indent=2,allow_nan=False)
    print('Finished. Results:',out,flush=True)


if __name__=='__main__':
    main()
