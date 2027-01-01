"""Mine trajectory/contrastive-label audit. Run: python analyze_mine_distribution.py
Dependencies: numpy, matplotlib (CPU only). No model or image decoding needed.
"""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ========================== EDIT HERE ==========================
TRAIN_ROOT = '/media/kemove/8T/ll/2/datasets/train'
VAL_ROOT = '/media/kemove/8T/ll/2/datasets/val'
OUTPUT_DIR = 'outputs/mine_distribution'
DT = 0.25                    # 20 simulator Hz / save every 5 ticks
HORIZON = 10                 # exactly 10 future speed_waypoints, 2.5 s
SKIP_FIRST = 10
FRAME_STRIDE = 1
FILTER_ROUTE_RESULTS = True  # same as previous train_scene_encoder.py
ALLOW_MISSING_RESULTS = False
SEED = 9876
PAIR_COUNT = 500_000          # uniformly sampled distinct ordered pairs per split
ANCHOR_COUNT = 512
QUEUE_SIZE = 4096            # simulated random dictionary, not the actual training FIFO
LAT_THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1., 1.5, 2., 3., 4.]
LON_THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1., 1.5, 2., 3., 4.]
HEATMAP_BIN_M = 0.5
# None = common bounds from both sets (99.9th percentile + report clipped points).
# Set e.g. (-25, 25, 0, 50) for Bench2Drive-style fixed lateral/forward limits.
HEATMAP_LIMITS = None
HEATMAP_PERCENTILE = 99.9
SAVE_SVG = True
# ===============================================================


def read_json(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p, 'rt', encoding='utf-8') as f:
        return json.load(f)


def route_valid(p):
    if not FILTER_ROUTE_RESULTS:
        return True, 'filter_disabled'
    f = next((p / n for n in ('results.json.gz', 'results.json') if (p/n).is_file()), None)
    if f is None:
        return ALLOW_MISSING_RESULTS, 'missing_results'
    try:
        r = read_json(f)
        if r['scores']['score_composed'] >= 100.:
            return True, 'perfect'
        inf = r['infractions']
        ok = (r['scores']['score_route'] > 94. and r['num_infractions'] ==
              len(inf['min_speed_infractions']) + len(inf['outside_route_lanes']))
        return ok, 'allowed_infractions' if ok else 'failed_quality'
    except (OSError, ValueError, KeyError, TypeError) as e:
        return False, f'invalid_results:{type(e).__name__}'


def summarize(x):
    x = np.asarray(x).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return {'n': 0}
    q = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    return {'n': int(len(x)), 'mean': float(x.mean()), 'std': float(x.std()),
            **{f'p{k:02d}': float(v) for k, v in zip(q, np.percentile(x, q))}}


def future_labels(m):
    # Exactly the unaugmented SimLingo get_waypoints coordinate transformation.
    local = (m[0, :3, :3].T @ (m[1:, :3, 3] - m[0, :3, 3]).T).T
    w = local[:, :2]
    v = np.linalg.norm(np.diff(np.vstack(([0., 0.], w)), axis=0), axis=1) / DT
    return w, v, local[:, 2]


def state(m):
    # Same mandatory fields as the existing Scene Encoder's default configuration.
    cmds = [int(m[k]) for k in ('command', 'next_command')]
    tp = np.asarray([m['target_point'], m['target_point_next']], dtype=float)
    speed = float(m['speed'])
    if any(c not in range(1, 7) for c in cmds) or tp.shape != (2, 2) or not np.isfinite(tp).all() or not np.isfinite(speed):
        raise ValueError('invalid ego state')
    return speed


def collect(root, split):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(root)
    routes = sorted(p for p in root.iterdir() if p.is_dir())
    counts, keys, result_status = Counter(), Counter(), Counter()
    reports, wp_parts, v_parts, z_parts, st_parts, rid_parts, frame_parts = [], [], [], [], [], [], []
    for rid, route in enumerate(routes):
        c = Counter()
        counts['route_dirs'] += 1
        report = {'split': split, 'route': route.name}
        if not (route/'measurements').is_dir() or not (route/'rgb').is_dir():
            counts['missing_folder_routes'] += 1
            reports.append(dict(report, status='missing_folder', valid_samples=0))
            continue
        ok, reason = route_valid(route)
        result_status[reason] += 1
        if not ok:
            counts['rejected_routes'] += 1
            reports.append(dict(report, status=reason, valid_samples=0))
            continue
        counts['accepted_routes'] += 1
        paths = {}
        for p in sorted((route/'measurements').iterdir()):
            stem = p.name.split('.')[0]
            if not p.is_file() or not stem.isdigit() or not p.name.endswith(('.json', '.json.gz')):
                continue
            i = int(stem)
            if i in paths:
                c['duplicate_frame_files'] += 1
            if i not in paths or p.name.endswith('.json.gz'):
                paths[i] = p
        mats, states = {}, {}
        for i, p in sorted(paths.items()):
            c['measurement_files'] += 1
            try:
                m = read_json(p)
                keys.update(m.keys())
                a = np.asarray(m['ego_matrix'], dtype=np.float64)
                if a.shape != (4, 4) or not np.isfinite(a).all():
                    raise ValueError('invalid matrix')
                mats[i] = a
                try:
                    speed = state(m)
                    # CARLA transform convention: forward z = sin(pitch), R[2,1] = -cos(pitch)*sin(roll).
                    pitch = np.degrees(np.arctan2(a[2,0], np.hypot(a[0,0], a[1,0])))
                    roll = np.degrees(np.arctan2(-a[2,1], a[2,2]))
                    states[i] = [speed, a[2,3], pitch, roll]
                except (KeyError, TypeError, ValueError):
                    c['invalid_state_frames'] += 1
            except (KeyError, TypeError, ValueError, OSError, EOFError) as e:
                c['invalid_measurements'] += 1
                if c['invalid_measurements'] <= 2:
                    print(f'  Invalid {p}: {e}', flush=True)
        wlist, vlist, zlist, slist, flist = [], [], [], [], []
        for i in sorted(mats):
            if i < SKIP_FIRST or (i-SKIP_FIRST) % FRAME_STRIDE:
                continue
            if not all(j in mats for j in range(i, i+HORIZON+1)):
                c['incomplete_windows'] += 1
                continue
            if i not in states:
                c['invalid_state_windows'] += 1
                continue
            if not (route/'rgb'/f'{i:04}.jpg').is_file():
                c['missing_rgb'] += 1
                continue
            w, v, z = future_labels(np.stack([mats[j] for j in range(i,i+HORIZON+1)]))
            if not (np.isfinite(w).all() and np.isfinite(v).all() and np.isfinite(z).all()):
                c['invalid_labels'] += 1
                continue
            wlist.append(w); vlist.append(v); zlist.append(z); slist.append(states[i]); flist.append(i)
        n = len(wlist)
        c['valid_samples'] = n
        if n:
            wp_parts.append(np.asarray(wlist, np.float32)); v_parts.append(np.asarray(vlist, np.float32))
            z_parts.append(np.asarray(zlist, np.float32)); st_parts.append(np.asarray(slist, np.float32))
            rid_parts.append(np.full(n, rid, np.int32)); frame_parts.append(np.asarray(flist, np.int32))
        counts.update(c)
        reports.append(dict(report, status=reason, **c))
        if rid % 20 == 0 or rid == len(routes)-1:
            print(f'[{split}] {rid+1}/{len(routes)} directories; valid samples={counts["valid_samples"]:,}', flush=True)
    print(f'[{split}] {dict(counts)}', flush=True)
    if not wp_parts:
        raise RuntimeError(f'{split}: no valid samples. Check dataset and route filter; status={dict(result_status)}')
    return dict(w=np.concatenate(wp_parts), v=np.concatenate(v_parts), z=np.concatenate(z_parts),
                states=np.concatenate(st_parts), rid=np.concatenate(rid_parts), frames=np.concatenate(frame_parts),
                counts=dict(counts), fields=dict(keys), route_status=dict(result_status), routes=reports)


def rms(a, b):
    return np.sqrt(np.mean((a-b)**2, axis=-1))


def pair_distances(d, rng):
    n = len(d['w'])
    if n < 2:
        raise ValueError('At least two samples required for pair statistics')
    # Avoid N^2 matrix; uniform sampling without self pairs, with replacement across draws.
    a = rng.integers(n, size=PAIR_COUNT)
    b = rng.integers(n-1, size=PAIR_COUNT)
    b += b >= a
    lat = rms(d['w'][a,:,1], d['w'][b,:,1]); lon = rms(d['v'][a], d['v'][b])
    same = d['rid'][a] == d['rid'][b]
    overlap = same & (np.abs(d['frames'][a]-d['frames'][b]) <= HORIZON)
    return lat, lon, same, overlap


def estimate_queue(d, rng):
    n = len(d['w'])
    # Each random anchor gets a uniform queue of distinct other examples, no replacement
    # within each queue. For small datasets use n-1 and disclose actual capacity.
    qsize = min(QUEUE_SIZE, n-1)
    anchors = rng.choice(n, min(ANCHOR_COUNT, n), replace=False)
    buffers = {k: np.empty((len(anchors), len(ts)), np.int32) for k, ts in
               [('lat', LAT_THRESHOLDS), ('lon', LON_THRESHOLDS), ('lat_cross', LAT_THRESHOLDS), ('lon_cross', LON_THRESHOLDS)]}
    cross_sizes = []
    for k, a in enumerate(anchors):
        b = rng.choice(n-1, qsize, replace=False); b += b >= a
        dl = rms(d['w'][b,:,1], d['w'][a,:,1]); dv = rms(d['v'][b], d['v'][a])
        cross = d['rid'][b] != d['rid'][a]; cross_sizes.append(int(cross.sum()))
        for name, dist, thresholds in [('lat',dl,LAT_THRESHOLDS),('lon',dv,LON_THRESHOLDS)]:
            buffers[name][k] = (dist[:,None] < np.asarray(thresholds)[None,:]).sum(0)
            buffers[name+'_cross'][k] = (dist[cross,None] < np.asarray(thresholds)[None,:]).sum(0)
    return buffers, qsize, len(anchors), np.asarray(cross_sizes)


def statistics(d, split, rng):
    lat, lon, same, overlap = pair_distances(d, rng)
    buffers, qsize, nanchors, cross_sizes = estimate_queue(d, rng)
    w, v, z, st = d['w'], d['v'], d['z'], d['states']
    summary = dict(split=split, counts=d['counts'], route_status=d['route_status'], measurement_field_counts=d['fields'],
        actual_queue_size=qsize, anchors=nanchors, sampled_pairs=len(lat), cross_route_pairs=int((~same).sum()),
        same_route_pairs=int(same.sum()), overlapping_pairs=int(overlap.sum()),
        queue_cross_route_candidates=summarize(cross_sizes),
        distributions={k:summarize(x) for k,x in {
            'future_x_m':w[:,:,0], 'future_y_m':w[:,:,1], 'endpoint_x_m':w[:,-1,0], 'endpoint_y_m':w[:,-1,1],
            'abs_max_y_m':np.abs(w[:,:,1]).max(1), 'future_planar_speed_mps':v, 'mean_future_speed_mps':v.mean(1),
            'future_local_z_m':z, 'current_speed_mps':st[:,0], 'global_elevation_m':st[:,1],
            'pitch_deg':st[:,2], 'roll_deg':st[:,3], 'speed_change_mps':v[:,-1]-st[:,0]}.items()},
        pair_rms={name:{kind:summarize(x[mask]) for kind,mask in [('all',np.ones(len(x),bool)),
                   ('cross_route',~same),('same_route',same),('nonoverlap',~overlap)]}
                  for name,x in [('lat_m',lat),('lon_mps',lon)]},
        per_timestep=[dict(t_s=(i+1)*DT,y_m=summarize(w[:,i,1]),v_mps=summarize(v[:,i]),z_m=summarize(z[:,i])) for i in range(HORIZON)])
    rows=[]
    for name, dist, thresholds in [('lat',lat,LAT_THRESHOLDS),('lon',lon,LON_THRESHOLDS)]:
        for j, t in enumerate(thresholds):
            p = dist < t; k = buffers[name][:,j]; kc = buffers[name+'_cross'][:,j]
            rows.append(dict(split=split, space=name, threshold=t, unit='m' if name=='lat' else 'm/s',
                positive_ratio=float(p.mean()),negative_ratio=float((~p).mean()),
                cross_route_positive_ratio=float(p[~same].mean()) if (~same).any() else None,
                nonoverlap_positive_ratio=float(p[~overlap].mean()) if (~overlap).any() else None,
                queue_size=qsize, anchor_count=nanchors, queue_positive_mean=float(k.mean()),
                queue_positive_p05=float(np.percentile(k,5)), queue_positive_p50=float(np.median(k)),
                queue_positive_p95=float(np.percentile(k,95)), queue_no_positive_ratio=float((k==0).mean()),
                queue_no_negative_ratio=float((k==qsize).mean()), queue_less_than_5_ratio=float((k<5).mean()),
                queue_cross_route_positive_mean=float(kc.mean()), queue_no_cross_route_positive_ratio=float((kc==0).mean())))
    return summary, rows, (lat,lon,same)


def savefig(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    if SAVE_SVG:
        fig.savefig(out/f'{name}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def heatmaps(data, out):
    # Horizontal plot coordinate = CARLA ego y (right), vertical = ego x (forward, down).
    b=HEATMAP_BIN_M
    if HEATMAP_LIMITS is None:
        lim = max(2*b, max(np.percentile(np.abs(d['w'][:,:,1]), HEATMAP_PERCENTILE) for d in data))
        lim=np.ceil(lim/b)*b
        tail=(100-HEATMAP_PERCENTILE)/2
        lo=min(0., min(np.percentile(d['w'][:,:,0],tail) for d in data))
        hi=max(b, max(np.percentile(d['w'][:,:,0],100-tail) for d in data))
        bounds=(-lim,lim,np.floor(lo/b)*b,np.ceil(hi/b)*b)
    else:
        bounds=HEATMAP_LIMITS
    l,r,f0,f1=map(float,bounds)
    if not (l<r and f0<f1 and b>0): raise ValueError('Invalid heatmap bounds/bin')
    ex=np.linspace(l,r,int(np.ceil((r-l)/b))+1); ey=np.linspace(f0,f1,int(np.ceil((f1-f0)/b))+1)
    hist=[]; reports=[]
    for d in data:
        h=np.histogram2d(d['w'][:,:,1].ravel(), d['w'][:,:,0].ravel(),bins=(ex,ey))[0].T
        hist.append(h)
        reports.append({'total_future_points':int(d['w'].shape[0]*HORIZON), 'plotted_points':int(h.sum()),
                        'outside_plot_points':int(d['w'].shape[0]*HORIZON-h.sum())})
    common=LogNorm(vmin=1,vmax=max(10.,max(h.max() for h in hist)))
    cmap=plt.get_cmap('Reds').copy(); cmap.set_bad('#eaeaf2')
    # Match the paper's red count map, pale background and downward forward axis. No car icon.
    for inds,name in [([0],'future_location_train'),([1],'future_location_val'),([0,1],'future_location_train_val')]:
        fig, axes=plt.subplots(1,len(inds),figsize=(4.4*len(inds),4.8),squeeze=False,constrained_layout=True)
        for ax,i in zip(axes[0],inds):
            im=ax.pcolormesh(ex,ey,np.ma.masked_less_equal(hist[i],0),cmap=cmap,norm=common,shading='flat')
            ax.set_facecolor('#eaeaf2'); ax.set_xlim(l,r); ax.set_ylim(f1,f0); ax.set_aspect('equal',adjustable='box')
            ax.set_xlabel('Lateral position (m)'); ax.set_ylabel('Forward position (m)')
            ax.set_title(('Train','Val')[i]); ax.tick_params(length=0,labelsize=9)
            for s in ax.spines.values(): s.set_visible(False)
            fig.colorbar(im,ax=ax,label='Count',shrink=.85,pad=.04)
        savefig(fig,out,name)
    return dict(bounds_m=[float(x) for x in bounds], lateral_bin_width_m=float(ex[1]-ex[0]), forward_bin_width_m=float(ey[1]-ey[0]),
                shared_color_max=float(common.vmax),train=reports[0],val=reports[1])


def diagnostic_plots(data, pairs, rows, out):
    for index, (name, label) in enumerate([('lat','Lateral RMS distance (m)'),('lon','Speed RMS distance (m/s)')]):
        fig,ax=plt.subplots(figsize=(6.2,4.2))
        for i, split in enumerate(('train','val')):
            x=pairs[i][index]; mask=~pairs[i][2]
            for subset, suffix, ls in [(x,'all','-'),(x[mask],'cross-route','--')]:
                if len(subset):
                    xx=np.sort(subset); yy=np.arange(1,len(xx)+1)/len(xx)
                    ax.plot(xx,yy,label=f'{split}: {suffix}',linestyle=ls)
        ax.set(xlabel=label,ylabel='Empirical cumulative probability',ylim=(0,1.02)); ax.grid(alpha=.2); ax.legend()
        savefig(fig,out,f'{name}_pair_rms_cdf')
        fig,ax=plt.subplots(figsize=(6.2,4.2))
        for split in ('train','val'):
            rr=[r for r in rows if r['split']==split and r['space']==name]
            ax.plot([r['threshold'] for r in rr],[r['queue_no_positive_ratio'] for r in rr], 'o-',label=f'{split}: no positive')
            ax.plot([r['threshold'] for r in rr],[r['queue_less_than_5_ratio'] for r in rr], 's--',label=f'{split}: fewer than 5')
        ax.set(xlabel=label+' threshold',ylabel='Fraction of anchors',ylim=(-.02,1.02)); ax.grid(alpha=.2); ax.legend()
        savefig(fig,out,f'{name}_threshold_coverage')
    for name,label,get in [('lateral_endpoint','Endpoint lateral displacement (m)',lambda d:d['w'][:,-1,1]),
        ('future_speed','Future planar speed (m/s)',lambda d:d['v'].ravel()),
        ('elevation','Global elevation (m)',lambda d:d['states'][:,1]),('pitch','Pitch (deg)',lambda d:d['states'][:,2]),
        ('roll','Roll (deg)',lambda d:d['states'][:,3])]:
        values=[get(d) for d in data]; lo=min(x.min() for x in values); hi=max(x.max() for x in values)
        if hi<=lo: lo-=.5; hi+=.5
        bins=np.linspace(lo,hi,81); fig,ax=plt.subplots(figsize=(6.2,4.2))
        for x,split in zip(values,('train','val')):
            ax.hist(x,bins=bins,weights=np.ones(len(x))/len(x),histtype='step',linewidth=1.5,label=split)
        ax.set(xlabel=label,ylabel='Fraction per bin'); ax.legend(); ax.grid(alpha=.2)
        savefig(fig,out,name)


def write_csv(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def main():
    out=Path(OUTPUT_DIR); out.mkdir(parents=True,exist_ok=True)
    data=[collect(TRAIN_ROOT,'train'),collect(VAL_ROOT,'val')]
    rows=[]; summaries={}; pairs=[]
    for d, split, seed in zip(data,('train','val'),(SEED,SEED+1)):
        s,r,p=statistics(d,split,np.random.default_rng(seed)); summaries[split]=s; rows.extend(r); pairs.append(p)
    heat=heatmaps(data,out)
    report=dict(config=dict(train_root=TRAIN_ROOT,val_root=VAL_ROOT,dt=DT,horizon=HORIZON,skip_first=SKIP_FIRST,
        frame_stride=FRAME_STRIDE,filter_route_results=FILTER_ROUTE_RESULTS,allow_missing_results=ALLOW_MISSING_RESULTS,
        pair_count=PAIR_COUNT,anchor_count=ANCHOR_COUNT,queue_size=QUEUE_SIZE,seed=SEED,
        labels='signed ego-frame y and planar segment speed; strict RMS < threshold; no future padding'),
        heatmap=heat,**summaries)
    with (out/'summary.json').open('w',encoding='utf-8') as f: json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    write_csv(out/'threshold_scan.csv',rows); write_csv(out/'route_summary.csv',[r for d in data for r in d['routes']])
    diagnostic_plots(data,pairs,rows,out)
    for split in ('train','val'):
        print(f'\n{split}: {summaries[split]["counts"]["valid_samples"]:,} samples')
        for space in ('lat','lon'):
            print(f'  {space}: threshold / positive% / queue median positives / zero-positive%')
            for r in rows:
                if r['split']==split and r['space']==space:
                    print(f'    {r["threshold"]:5.2f}  {100*r["positive_ratio"]:7.3f}%  {r["queue_positive_p50"]:7.1f}  {100*r["queue_no_positive_ratio"]:7.2f}%')
    print(f'\nSaved to {out.resolve()}. Send summary.json and threshold_scan.csv (plus heatmap if useful).')


if __name__ == '__main__':
    main()
