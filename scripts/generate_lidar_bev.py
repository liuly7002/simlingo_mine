#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MineVLA: synchronized LiDAR -> BEV input tensor; Python 3.8+.
No command-line arguments. Edit configuration below and run directly.
Dependencies: numpy, laspy + LAZ backend (lazrs); Pillow only for PNG.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
import os
import time
import numpy as np

# ============================ 配置 ============================
DATASET_ROOT = Path('/media/kemove/8T/ll/2/datasets')
SPLITS = ('train', 'val')
OUTPUT_FOLDER = 'lidar_bev'   # 每条路线内的输出目录，不改变原始文件

# 所有距离单位均为 m
X_RANGE = (-20.0, 80.0)       # 自车后方20m、前方80m
Y_RANGE = (-50.0, 50.0)       # 自车左右各50m，y向右为正
Z_RANGE = (-10.0, 20.0)       # 自车坐标系高度范围，不是离地高度
RESOLUTION = 0.5              # m/cell，输出 200 x 200
DENSITY_MAX = 32              # log-density 饱和点数

SAVE_PNG = False              # True: 同时保存 RGB PNG；False: 只生成训练用 NPZ
SAVE_RAW_LAYERS = False       # True: NPZ额外保存米制max_z/min_z、count、observed
OVERWRITE = False             # False: 校验后跳过已有NPZ；True: 重新生成
NUM_WORKERS = 4               # CPU线程数，不使用GPU；1为串行
CHECK_FRAME_ALIGNMENT = True  # 核对 rgb/lidar/measurements/boxes 帧号和缺帧
MAX_ROUTES_PER_SPLIT = None    # None: 全部路线；试运行可改为1
MAX_FRAMES_PER_ROUTE = None   # None: 全部帧；试运行可改为20
PRINT_EVERY = 100             # 每隔多少个样本打印一次进度
# ==============================================================

VERSION = 'mine-lidar-bev-geometry-v1'


def make_config():
    if not SPLITS or len(set(SPLITS)) != len(SPLITS) or any(s not in ('train', 'val') for s in SPLITS):
        raise ValueError('SPLITS must contain train and/or val without duplicates')
    if Path(OUTPUT_FOLDER).name != OUTPUT_FOLDER or OUTPUT_FOLDER in ('', '.', '..', 'rgb', 'rgb_augmented', 'lidar', 'measurements', 'boxes', 'language_labels'):
        raise ValueError('OUTPUT_FOLDER must be a separate folder name')
    for r in (X_RANGE, Y_RANGE, Z_RANGE):
        if len(r) != 2 or not np.isfinite(r).all() or r[0] >= r[1]:
            raise ValueError('Invalid XYZ range: {}'.format(r))
    if not np.isfinite(RESOLUTION) or RESOLUTION <= 0 or DENSITY_MAX <= 0 or not np.isfinite(DENSITY_MAX):
        raise ValueError('Invalid resolution or density normalization')
    dims = [(r[1] - r[0]) / RESOLUTION for r in (X_RANGE, Y_RANGE)]
    h, w = map(round, dims)
    if min(h, w) < 1 or not np.allclose(dims, [h, w], rtol=0, atol=1e-8):
        raise ValueError('XY range must be divisible by resolution')
    if type(NUM_WORKERS) is not int or NUM_WORKERS < 1 or type(PRINT_EVERY) is not int or PRINT_EVERY < 1:
        raise ValueError('Invalid worker or print interval')
    for v in (MAX_ROUTES_PER_SPLIT, MAX_FRAMES_PER_ROUTE):
        if v is not None and (type(v) is not int or v < 1):
            raise ValueError('Sample limit must be None or a positive integer')
    return dict(version=VERSION, channel_order=['max_z', 'min_z', 'log_density'],
                channel_mode='geometry', x_range_m=list(X_RANGE), y_range_m=list(Y_RANGE),
                z_range_m=list(Z_RANGE), resolution_m=RESOLUTION, density_max=DENSITY_MAX,
                shape=[3, h, w], dtype='float32', value_range=[0.0, 1.0],
                coordinate_system='CARLA ego frame: x forward, y right, z up; no additional extrinsic transform',
                layout='CHW; row 0 forward, col 0 left; XY half-open, Z inclusive; empty cell all zero',
                save_raw_layers=SAVE_RAW_LAYERS)


def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()


def rasterize(xyz, cfg):
    """Same max/min/log-density formulation and layout as the original 02 geometry mode.
    This pure function can also be imported for online inference on ego-frame XYZ.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError('Expected nonempty Nx3 point cloud')
    if not np.isfinite(xyz).all():
        raise ValueError('Point cloud contains NaN or Inf')
    _, h, w = cfg['shape']
    x0, x1 = cfg['x_range_m']; y0, y1 = cfg['y_range_m']; z0, z1 = cfg['z_range_m']
    res = cfg['resolution_m']
    x, y, z = xyz.T
    keep = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (z >= z0) & (z <= z1)
    if not keep.any():
        raise ValueError('No points within configured XYZ bounds; check data/coordinate system')
    x, y, z = x[keep], y[keep], z[keep]
    # Clip only possible floating-point rounding at the upper bin edge.
    row = h - 1 - np.clip(np.floor((x - x0) / res).astype(np.int64), 0, h-1)
    col = np.clip(np.floor((y - y0) / res).astype(np.int64), 0, w-1)
    ids = row * w + col
    count = np.bincount(ids, minlength=h*w).astype(np.int32)
    observed = count > 0
    max_z = np.full(h*w, -np.inf, dtype=np.float64)
    min_z = np.full(h*w, np.inf, dtype=np.float64)
    np.maximum.at(max_z, ids, z)
    np.minimum.at(min_z, ids, z)
    max_z[~observed] = np.nan
    min_z[~observed] = np.nan
    def height(a):
        return np.nan_to_num(np.clip((a-z0)/(z1-z0), 0, 1), nan=0.)
    density = np.clip(np.log1p(count)/np.log1p(cfg['density_max']), 0, 1)
    bev = np.stack((height(max_z), height(min_z), density)).reshape(3,h,w).astype(np.float32)
    result = {'bev': bev}
    if cfg['save_raw_layers']:
        result.update(max_z=max_z.reshape(h,w).astype(np.float32), min_z=min_z.reshape(h,w).astype(np.float32),
                      count=count.reshape(h,w), observed=observed.reshape(h,w))
    return result


def index_frames(folder, suffixes):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        for suffix in suffixes:
            if p.name.lower().endswith(suffix) and p.name[:-len(suffix)].isdigit():
                stem = p.name[:-len(suffix)]; frame = int(stem)
                if frame in result:
                    raise ValueError('Duplicate frame {}: {} / {}'.format(frame, result[frame], p))
                result[frame] = p
                break
    if not result:
        raise ValueError('No numbered frames in {}'.format(folder))
    return result


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists(): tmp.unlink()


def atomic_npz(path, layers):
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('wb') as fp:
            np.savez_compressed(fp, **layers)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists(): tmp.unlink()


def save_png(path, bev):
    from PIL import Image
    tmp = path.with_name(path.name + '.tmp')
    try:
        rgb = np.rint(np.clip(bev.transpose(1,2,0),0,1)*255).astype(np.uint8)
        Image.fromarray(rgb, mode='RGB').save(str(tmp), format='PNG')
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists(): tmp.unlink()


def source_identity(path):
    st = path.stat()
    return dict(name=path.name, size=st.st_size, mtime_ns=st.st_mtime_ns)


def load_existing(path, cfg, source, cfg_sha):
    # Also checks shape, dtype, range and provenance, rather than skipping on existence alone.
    with np.load(str(path), allow_pickle=False) as data:
        if data['config_sha256'].item() != cfg_sha or json.loads(data['source'].item()) != source:
            raise ValueError('Existing NPZ config/source mismatch')
        bev = data['bev']
        if list(bev.shape) != cfg['shape'] or bev.dtype != np.float32 or not np.isfinite(bev).all() or bev.min() < 0 or bev.max() > 1:
            raise ValueError('Invalid existing BEV tensor')
        if cfg['save_raw_layers']:
            h,w=cfg['shape'][1:]
            count=data['count']; obs=data['observed']; hi=data['max_z']; lo=data['min_z']
            if any(a.shape != (h,w) for a in (count,obs,hi,lo)) or count.dtype != np.int32 or obs.dtype != np.bool_ or hi.dtype != np.float32 or lo.dtype != np.float32 or not np.array_equal(obs,count>0) or np.any(count<0) or not np.isfinite(hi[obs]).all() or not np.isfinite(lo[obs]).all() or not np.isnan(hi[~obs]).all() or not np.isnan(lo[~obs]).all() or np.any(hi[obs]<lo[obs]):
                raise ValueError('Invalid existing raw layers')
        return bev


def read_xyz(path):
    import laspy
    # Single-thread LAZ decoder where available: outer threads handle parallelism.
    backends = laspy.LazBackend.detect_available()
    if path.suffix.lower() == '.laz' and not backends:
        raise RuntimeError('No LAZ backend. Install laspy[lazrs] in the active environment.')
    backend = laspy.LazBackend.Lazrs if laspy.LazBackend.Lazrs in backends else None
    with laspy.open(str(path), laz_backend=backend) as reader:
        las = reader.read()
        xyz = np.column_stack((las.x,las.y,las.z))
        if len(xyz) != reader.header.point_count:
            raise ValueError('LAZ header/decoded point count mismatch')
    return xyz


def process_frame(src, dest, stem, cfg, cfg_sha):
    npz = dest/(stem+'.npz'); png = dest/(stem+'.png')
    source = source_identity(src)
    if npz.exists() and not OVERWRITE:
        try:
            bev = load_existing(npz,cfg,source,cfg_sha)
        except Exception as e:
            raise RuntimeError('{}: {}. Set OVERWRITE=True to regenerate.'.format(npz,e)) from e
        # Enabling PNG later requires no LAZ decoding. Refresh older PNG after NPZ regeneration.
        if SAVE_PNG and (not png.exists() or png.stat().st_mtime_ns < npz.stat().st_mtime_ns):
            save_png(png,bev)
            return 'png_only'
        return 'skipped'
    xyz = read_xyz(src)
    layers = rasterize(xyz,cfg)
    if source_identity(src) != source:
        raise RuntimeError('Source file changed during decoding: {}'.format(src))
    layers.update(config_sha256=np.asarray(cfg_sha), source=np.asarray(json.dumps(source,sort_keys=True)))
    atomic_npz(npz,layers)
    if SAVE_PNG:
        save_png(png,layers['bev'])
    return 'new'


def audit_route(route):
    rgb = index_frames(route/'rgb', ('.jpg','.jpeg','.png'))
    lidar = index_frames(route/'lidar', ('.laz','.las'))
    issues=[]
    if CHECK_FRAME_ALIGNMENT:
        mods = {'rgb':rgb,'lidar':lidar}
        for name in ('measurements','boxes'):
            try: mods[name] = index_frames(route/name, ('.json.gz',))
            except Exception as e:
                issues.append(str(e)); mods[name]={}
        all_ids = set().union(*(set(x) for x in mods.values()))
        for name,idx in mods.items():
            missing=sorted(all_ids-set(idx))
            if missing:
                issues.append('{} missing {} frames; first IDs={}'.format(name,len(missing),missing[:12]))
        ordered=sorted(all_ids)
        gaps=[(a+1,b-1) for a,b in zip(ordered,ordered[1:]) if b>a+1]
        if gaps:
            issues.append('Frame IDs missing from all modalities: {}'.format(gaps[:12]))
    else:
        missing=sorted(set(rgb)-set(lidar))
        if missing: issues.append('RGB has {} missing LiDAR frames; first IDs={}'.format(len(missing),missing[:12]))
    common=sorted(set(rgb)&set(lidar))
    if not common:
        raise RuntimeError('No synchronized RGB/LiDAR frames: {}'.format(route))
    # Match output names to RGB stems, even if the raw LiDAR uses different padding.
    jobs=[(lidar[i],rgb[i].stem) for i in common]
    return jobs,issues


def process_route(route, cfg, cfg_sha, pool):
    jobs,issues = audit_route(route)
    for msg in issues: print('  ALIGNMENT WARNING:',msg,flush=True)
    n_total=len(jobs)
    if MAX_FRAMES_PER_ROUTE is not None: jobs=jobs[:MAX_FRAMES_PER_ROUTE]
    dest=route/OUTPUT_FOLDER; dest.mkdir(parents=True,exist_ok=True)
    meta=dest/'bev_config.json'
    if meta.exists() and json.loads(meta.read_text(encoding='utf-8')) != cfg:
        if not OVERWRITE:
            raise RuntimeError('BEV config changed: {}. Set OVERWRITE=True or choose another output folder.'.format(meta))
        if len(jobs)!=n_total:
            raise RuntimeError('Do not change existing route config during a partial frame run. Remove MAX_FRAMES_PER_ROUTE or change OUTPUT_FOLDER.')
    atomic_json(meta,cfg)
    def work(job):
        src,stem=job
        try: return process_frame(src,dest,stem,cfg,cfg_sha),None
        except Exception as e: return 'failed','{}: {}'.format(src,e)
    counts=Counter(); start=time.monotonic()
    results=map(work,jobs) if pool is None else pool.map(work,jobs)
    for i,(status,error) in enumerate(results,1):
        counts[status]+=1
        if error: print('  FAILED:',error,flush=True)
        if i%PRINT_EVERY==0 or i==len(jobs):
            print('  {}/{} | new={} skipped={} png_only={} failed={} | {:.1f}s'.format(i,len(jobs),counts['new'],counts['skipped'],counts['png_only'],counts['failed'],time.monotonic()-start),flush=True)
    counts['alignment_issues']=len(issues)
    counts['target_frames']=len(jobs)
    return counts


def main():
    cfg=make_config(); cfg_sha=fingerprint(cfg)
    try: import laspy
    except ImportError as e:
        raise RuntimeError('Install laspy[lazrs] in the current Python environment.') from e
    if SAVE_PNG:
        from PIL import Image  # fail before processing if dependency is absent
    if not DATASET_ROOT.is_dir(): raise FileNotFoundError(DATASET_ROOT)
    groups={}
    for split in SPLITS:
        base=DATASET_ROOT/split
        if not base.is_dir(): raise FileNotFoundError(base)
        routes=sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith('.'))
        if not routes: raise RuntimeError('No routes in {}'.format(base))
        groups[split]=routes if MAX_ROUTES_PER_SPLIT is None else routes[:MAX_ROUTES_PER_SPLIT]
    print('Dataset: {} | shape={} | PNG={} | raw={} | workers={}'.format(DATASET_ROOT,cfg['shape'],SAVE_PNG,SAVE_RAW_LAYERS,NUM_WORKERS),flush=True)
    print('Mode: all aligned RGB/LiDAR frames, both scene types; no route-quality filtering.',flush=True)
    if MAX_ROUTES_PER_SPLIT is not None or MAX_FRAMES_PER_ROUTE is not None:
        print('WARNING: partial run enabled; not a complete dataset.',flush=True)
    start=time.monotonic(); total=Counter(); pool=ThreadPoolExecutor(max_workers=NUM_WORKERS) if NUM_WORKERS>1 else None
    try:
        for split,routes in groups.items():
            sub=Counter()
            for i,route in enumerate(routes,1):
                print('\n[{} {}/{}] {}'.format(split,i,len(routes),route.name),flush=True)
                try: counts=process_route(route,cfg,cfg_sha,pool)
                except Exception as e:
                    counts=Counter(route_failures=1); print('  ROUTE FAILED:',e,flush=True)
                sub.update(counts)
            print('\n{} summary: {}'.format(split,dict(sub)),flush=True)
            total.update(sub)
    finally:
        if pool is not None: pool.shutdown(wait=True)
    print('\nTOTAL: {} | elapsed={:.1f}s'.format(dict(total),time.monotonic()-start),flush=True)
    if total['failed'] or total['route_failures'] or total['alignment_issues']:
        print('Incomplete or inconsistent dataset: inspect the warnings/failures above before training.',flush=True)
        raise SystemExit(1)
    print('Finished. BEV files are in each route/{}.'.format(OUTPUT_FOLDER),flush=True)


if __name__ == '__main__':
    main()
