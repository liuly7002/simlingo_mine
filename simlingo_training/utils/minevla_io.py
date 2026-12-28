"""Shared MineVLA checkpoint and observation contracts.

The pretrained scene head is imported from the user's actual, working
scene_encoder/train_scene_encoder.py, rather than reimplemented here.
"""
import gzip
import hashlib
import inspect
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_FIELDS = ('scene_description', 'risk_assessment', 'driving_reasoning', 'driving_decision')
BEV_CONTRACT = dict(version='mine-lidar-bev-geometry-v1', channel_mode='geometry',
                    channel_order=['max_z', 'min_z', 'log_density'],
                    x_range_m=[-20., 80.], y_range_m=[-50., 50.], z_range_m=[-10., 20.],
                    resolution_m=.5, density_max=32, shape=[3, 200, 200],
                    dtype='float32', value_range=[0., 1.])


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.name.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def route_valid(route):
    """Original SimLingo quality criterion, same as scene pretraining."""
    route = Path(route)
    p = next((route/n for n in ('results.json.gz', 'results.json') if (route/n).is_file()), None)
    if p is None:
        return False
    r = read_json(p)
    if r['scores']['score_composed'] >= 100.:
        return True
    inf = r['infractions']
    return (r['scores']['score_route'] > 94. and r['num_infractions'] ==
            len(inf['min_speed_infractions']) + len(inf['outside_route_lanes']))


def scene_module():
    from scene_encoder import train_scene_encoder
    expected = PROJECT_ROOT/'scene_encoder'/'train_scene_encoder.py'
    if Path(train_scene_encoder.__file__).resolve() != expected.resolve():
        raise ImportError('Scene encoder must be the local trained implementation: {}'.format(expected))
    return train_scene_encoder


@lru_cache(maxsize=2)
def load_scene_checkpoint(path):
    """Only load a trusted, locally generated checkpoint. Never silently replace it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError('Missing pretrained scene checkpoint: {}'.format(p))
    kw = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kw['weights_only'] = False
    ckpt = torch.load(str(p), **kw)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get('cfg'), dict) or 'encoder' not in ckpt:
        raise ValueError('Expected best_encoder.pt with cfg and online encoder state_dict')
    cfg = ckpt['cfg']
    for key, value in dict(HORIZON=10, DT=.25, IMAGE_SIZE=448, NUM_PATCHES=2,
                           CUT_BOTTOM=True, USE_TERRAIN_STATE=True,
                           USE_TARGET_POINTS=True, USE_NEXT_COMMAND=True).items():
        if cfg.get(key) != value:
            raise ValueError('Unexpected pretrained config {}={}'.format(key, cfg.get(key)))
    if int(ckpt.get('vision_dim', -1)) != 896 or int(ckpt.get('ego_dim', -1)) != 20:
        raise ValueError('Expected trained visual/state dimensions 896/20')
    if scene_module().state_dim(cfg) != 20:
        raise ValueError('Local scene implementation disagrees with checkpoint')
    return ckpt


def scene_state(measurement, cfg):
    """Exact state order/normalization from the pretrained script, not a new definition."""
    state = np.asarray(scene_module().ego_state(measurement, cfg), dtype=np.float32)
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError('Invalid 20D scene state')
    return state


def load_bev_config(path):
    cfg = read_json(path)
    for k, v in BEV_CONTRACT.items():
        if cfg.get(k) != v:
            raise ValueError('{}: incompatible BEV {}={!r}; expected {!r}'.format(path,k,cfg.get(k),v))
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()


def load_bev(path, cfg_sha):
    with np.load(str(path), allow_pickle=False) as z:
        if str(z['config_sha256'].item()) != cfg_sha:
            raise ValueError('{}: BEV configuration hash mismatch'.format(path))
        a = z['bev']
        if a.dtype != np.float32 or a.shape != (3, 200, 200) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError('{}: invalid BEV'.format(path))
        return a


def read_language(path, frame, route, use_review=False):
    """Return four text fields or None; never expose review/provenance as model text."""
    if not Path(path).is_file():
        return None, 'missing'
    doc = read_json(path)
    if doc.get('frame_id') != frame or doc.get('route') != route:
        raise ValueError('{}: label route/frame mismatch'.format(path))
    label = doc.get('label')
    if not isinstance(label, dict) or type(label.get('requires_review')) is not bool:
        raise ValueError('{}: invalid label wrapper'.format(path))
    for k in LANGUAGE_FIELDS:
        if not isinstance(label.get(k), str) or not label[k].strip():
            raise ValueError('{}: invalid language field {}'.format(path,k))
    if label['requires_review'] and not use_review:
        return None, 'review'
    # JSON output with the four fields, no requires_review or offline expert information.
    return json.dumps({k:label[k].strip() for k in LANGUAGE_FIELDS}, ensure_ascii=False), 'accepted'
