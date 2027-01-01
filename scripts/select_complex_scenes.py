#!/usr/bin/env python3
"""Binary mine driving scene selector. Original risk gate + adaptive keyframe policy, in memory.
Writes only the final scene_complexity.json per route. No model calls; standard library only.
Complex = selected for language reasoning; simple = not selected, NOT a safety certification.
Edit configuration below; no command line arguments required.
"""
from pathlib import Path
import collections
import gzip
import json
import math
import time

# ====================== 配置 ======================
DATASET_ROOT = Path('/media/kemove/8T/ll/2/datasets')
SPLITS = ('train', 'val')
FRAME_DT = 0.25                  # 采样间隔；若其他路线频率不同，必须调整
HISTORY_FRAMES = 2               # 用过去 0.5 s 估计距离变化
HOLD_SECONDS = 0.5               # 复杂事件结束后保留短时上下文（仅过去帧）
PATH_LOOKAHEAD_M = 30.0           # 用于弯道与局部路径几何
SHARP_TURN_DEG = 30.0            # 路径航向变化描述阈值
JUNCTION_NEAR_M = 12.0           # 地图连接点仅作为复杂度代理
USE_JUNCTION_RULE = True
ACTOR_RADIUS_M = 60.0
PATH_MARGIN_M = 1.0
CLOSE_GAP_M = 3.0               # 近似车体纵向间距筛选阈值
CLOSE_HEADWAY_S = 1.5           # 不是矿车安全跟车时距标准
CLOSING_RATE_MPS = 0.8
CLOSING_LOOKAHEAD_S = 3.0
CLOSING_GAP_M = 12.0
SIDE_GAP_M = 2.0
PREDICT_SECONDS = 2.0           # 简化恒速/恒航向冲突筛选，不是实际未来轨迹
PREDICT_STEP_S = 0.5
PREDICT_MARGIN_M = 0.25
STATIC_LOOKAHEAD_M = 20.0
STRONG_DECEL_MPS2 = 3.0
STOP_SPEED_MPS = 0.5
DUST_THRESHOLD = 50.0           # CARLA 环境设置值，不是真实可见度
FOG_THRESHOLD = 60.0
FOG_START_MAX_M = 40.0
RAIN_THRESHOLD = 90.0
NIGHT_SUN_DEG = -3.0
USE_WEATHER_RULE = True
UNKNOWN_AS_COMPLEX = True       # 有完整输入但关键证据缺失，保守送审/标注
MANIFEST_NAME = 'scene_complexity.json'
ESTIMATED_GOODPUT = 0.204       # 仅估算标注耗时，不参与分类
MAX_ROUTES_PER_SPLIT = None

# 自适应筛选参数（与原 07 完全一致）
STABLE_INTERVAL_S = 1.0       # 持续复杂场景：最多间隔 1 s
EVENT_MIN_INTERVAL_S = 0.5    # 普通状态变化最小标注间隔；紧急变化不受此限制
CONFIRM_FRAMES = 2            # 普通变化持续两帧才触发，避免阈值抖动
GEOMETRY_CLEAR_FRAMES = 3      # 几何危险立即进入，连续三帧消失才解除
CRITICAL_FOLLOWUP_S = 0.5     # 关键危险状态变化后补一个短间隔关键帧
STOP_ENTER_MPS = 0.5
STOP_EXIT_MPS = 1.0          # 停车/起步滞回
KEYFRAME_ACTOR_RADIUS_M = 35.0
ACTOR_SWITCH_MARGIN_M = 3.0  # 新候选需明显更近才替代仍有效的旧候选
REMOVE_LEGACY_KEYFRAME_FILE = True  # 仅当旧文件与新筛选结果一致时，删除旧 language_keyframes.json
# ==================================================

VERSION = 'mine-complexity-binary-v2'
LEGACY_KEYFRAME_VERSION = 'mine-language-keyframes-v1'
LEGACY_KEYFRAME_FILE = 'language_keyframes.json'
HAZARD_FIELDS = ('vehicle_hazard','walker_hazard','walker_close','light_hazard','stop_sign_hazard')
META_CLASSES = {'ego_car','ego_info','weather'}

def num(v):
    return isinstance(v, (int,float)) and not isinstance(v,bool) and math.isfinite(v)

def xy(v):
    if isinstance(v,(list,tuple)) and len(v)>=2 and all(num(x) for x in v[:2]):
        return float(v[0]),float(v[1])
    return None

def extent(b):
    e=xy(b.get('extent'))
    return e if e and min(e)>0 else None

def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        return json.load(f)

def atomic_json(path,obj):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def index(folder, suffixes):
    result={}
    if not folder.is_dir(): raise FileNotFoundError(folder)
    for p in sorted(folder.iterdir()):
        if not p.is_file(): continue
        for s in suffixes:
            if p.name.lower().endswith(s) and p.name[:-len(s)].isdigit():
                i=int(p.name[:-len(s)])
                if i in result: raise ValueError(f'Duplicate frame {i}: {result[i]} / {p}')
                result[i]=p
                break
    return result

def angle_diff(a,b):
    return math.atan2(math.sin(a-b),math.cos(a-b))

def path_segments(route):
    if not isinstance(route,list): return []
    pts=[(0.,0.)]
    for v in route:
        p=xy(v)
        if p is None: return []
        if math.dist(p,pts[-1])>=0.1: pts.append(p)
    seg=[]; s=0.
    for a,b in zip(pts,pts[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1]; length=math.hypot(dx,dy)
        seg.append((a,dx/length,dy/length,length,s,math.atan2(dy,dx)))
        s+=length
    return seg

def project(p,seg):
    # Signed cross-track and arc length on nearest route segment; origin, not physical clearance.
    best=None
    for a,ux,uy,length,s,h in seg:
        dx,dy=p[0]-a[0],p[1]-a[1]
        t=max(0.,min(length,dx*ux+dy*uy)); ex,ey=dx-t*ux,dy-t*uy
        d=math.hypot(ex,ey)
        if best is None or d<best[0]: best=(d,s+t,h)
    return best

def path_pose(seg,s):
    if s<0: s=0.
    for a,ux,uy,length,start,h in seg:
        if s<=start+length: return (a[0]+(s-start)*ux,a[1]+(s-start)*uy),h
    return None # never extrapolate beyond known path

def projected_extents(e,angle):
    c,s=abs(math.cos(angle)),abs(math.sin(angle))
    return e[0]*c+e[1]*s,e[0]*s+e[1]*c

def overlap(p1,e1,h1,p2,e2,h2,margin):
    # SAT for two approximate oriented rectangles around actor origins, with inflation.
    u1=(math.cos(h1),math.sin(h1)); v1=(-u1[1],u1[0])
    u2=(math.cos(h2),math.sin(h2)); v2=(-u2[1],u2[0])
    d=(p2[0]-p1[0],p2[1]-p1[1]); dot=lambda a,b:a[0]*b[0]+a[1]*b[1]
    for axis in (u1,v1,u2,v2):
        r1=(e1[0]+margin/2)*abs(dot(u1,axis))+(e1[1]+margin/2)*abs(dot(v1,axis))
        r2=(e2[0]+margin/2)*abs(dot(u2,axis))+(e2[1]+margin/2)*abs(dot(v2,axis))
        if abs(dot(d,axis))>r1+r2: return False
    return True

def assess(m,boxes,old_m=None,old_boxes=None):
    if not isinstance(m,dict) or not isinstance(boxes,list) or any(not isinstance(b,dict) for b in boxes):
        raise ValueError('Invalid measurements/boxes structure')
    reasons=set(); uncertain=set(); cues=set()
    ego=next((b for b in boxes if b.get('class')=='ego_car'),{})
    info=next((b for b in boxes if b.get('class')=='ego_info'),{})
    weather=next((b for b in boxes if b.get('class')=='weather'),{})
    es=extent(ego); speed=m.get('speed'); target=m.get('target_speed')
    if es is None: uncertain.add('missing_ego_extent')
    if not num(speed) or speed<0: uncertain.add('missing_ego_speed'); speed=None
    if not num(target): uncertain.add('missing_target_speed')
    for k in HAZARD_FIELDS:
        if m.get(k) is True: reasons.add('expert_'+k)
    if any(type(m.get(k)) is not bool for k in ('vehicle_hazard','walker_hazard')):
        uncertain.add('missing_core_hazard_state')
    if m.get('changed_route') is True: reasons.add('adjusted_travel_path')
    if m.get('command') in (5,6): reasons.add('intended_lateral_route_adjustment')
    # Map connection is a proxy for interaction complexity, not a claimed physical junction.
    if USE_JUNCTION_RULE:
        dj=info.get('distance_to_junction')
        if m.get('junction') is True or info.get('is_in_junction') is True or (num(dj) and 0<=dj<=JUNCTION_NEAR_M):
            cues.add('map_connection_or_approach')
    seg=path_segments(m.get('route_original'))
    if not seg: seg=path_segments(m.get('route'))
    if not seg: uncertain.add('missing_local_path')
    headings=[0.]+[t[-1] for t in seg if t[4]<PATH_LOOKAHEAD_M]
    # Heading span (unwrapped) detects turns and S-bends within the local planned path.
    unwrapped=[headings[0]]
    for h0,h1 in zip(headings,headings[1:]): unwrapped.append(unwrapped[-1]+angle_diff(h1,h0))
    turn=math.degrees(max(unwrapped)-min(unwrapped))
    if turn>=SHARP_TURN_DEG: reasons.add('substantial_path_heading_change')
    braking=m.get('brake') is True or m.get('control_brake') is True
    if braking and speed is not None and speed>1.:
        cues.add('braking_while_moving')
        if num(target) and speed-target>=1.5: reasons.add('braking_with_substantial_speed_reduction')
    if braking and num(target) and target<=STOP_SPEED_MPS: reasons.add('braking_to_stop_or_wait')
    decel=None
    if isinstance(old_m,dict) and num(old_m.get('speed')) and speed is not None:
        decel=(speed-old_m['speed'])/(HISTORY_FRAMES*FRAME_DT)
        if decel<=-STRONG_DECEL_MPS2: reasons.add('substantial_recent_deceleration')
    if USE_WEATHER_RULE:
        def ge(k,v): return num(weather.get(k)) and weather[k]>=v
        if ge('dust_storm',DUST_THRESHOLD): reasons.add('strong_dust_setting')
        if ge('fog_density',FOG_THRESHOLD) and num(weather.get('fog_distance')) and weather['fog_distance']<=FOG_START_MAX_M: reasons.add('dense_near_fog_setting')
        if ge('precipitation',RAIN_THRESHOLD): reasons.add('heavy_precipitation_setting')
        if num(weather.get('sun_altitude_angle')) and weather['sun_altitude_angle']<=NIGHT_SUN_DEG: reasons.add('night_setting')
        if not weather: uncertain.add('missing_weather_context')
    previous={b.get('id'):b for b in (old_boxes or []) if isinstance(b,dict) and b.get('id') is not None}
    actors=[b for b in boxes if b.get('class') not in META_CLASSES]
    ids={b.get('id') for b in actors if b.get('id') is not None}
    for flag,field in [('vehicle_hazard','vehicle_affecting_id'),('walker_hazard','walker_affecting_id')]:
        if m.get(flag) is True and m.get(field) not in ids: uncertain.add('unresolved_'+flag)
    for b in actors:
        p=xy(b.get('position')); cls=b.get('class'); aid=b.get('id')
        if p is None: uncertain.add('object_position_missing'); continue
        x,y=p; d=math.hypot(x,y)
        if d>ACTOR_RADIUS_M: continue
        ex=extent(b); yaw=b.get('yaw'); v=b.get('speed')
        if cls=='static' and not num(v): v=0.
        if es is None or ex is None or not num(yaw):
            if d<=STATIC_LOOKAHEAD_M: uncertain.add('nearby_object_geometry_missing')
            continue
        # Ignore clearly separated elevations when positions and extents support this.
        pos=b.get('position'); ee=ego.get('extent'); be=b.get('extent')
        if all(isinstance(z,(list,tuple)) and len(z)>=3 and num(z[2]) for z in (pos,ee,be)):
            if abs(pos[2])>ee[2]+be[2]+1.: continue
        if not num(v):
            if d<=STATIC_LOOKAHEAD_M: uncertain.add('nearby_object_motion_missing')
            v=None
        elif v<0:
            # Some source actor speeds are negative. Treat as potentially reversing,
            # not missing; use signed heading projection only as a screening assumption.
            if d<=STATIC_LOOKAHEAD_M: cues.add('nearby_negative_speed_record')
        proj=project(p,seg); along_gap=None; near_path=False
        if proj:
            lateral,s,h=proj; lx,ly=projected_extents(ex,angle_diff(yaw,h))
            near_path=(x>0 and s>0 and lateral<=es[1]+ly+PATH_MARGIN_M)
            along_gap=s-es[0]-lx
        ox,oy=projected_extents(ex,yaw)
        side_gap=abs(y)-es[1]-oy
        old_p=xy(previous.get(aid,{}).get('position')) if aid is not None else None
        rate=(d-math.hypot(*old_p))/(HISTORY_FRAMES*FRAME_DT) if old_p else None
        closing=(-rate if rate is not None else None)
        if overlap((0.,0.),es,0.,p,ex,yaw,PREDICT_MARGIN_M): reasons.add('very_close_approximate_footprints')
        if abs(x)<=es[0]+ox+2 and side_gap<=SIDE_GAP_M: reasons.add('restricted_lateral_space')
        if cls=='walker' and (d<=20. or (near_path and along_gap is not None and along_gap<=STATIC_LOOKAHEAD_M)):
            reasons.add('nearby_pedestrian_interaction')
        if near_path and along_gap is not None:
            if cls=='static' or (v is not None and abs(v)<=STOP_SPEED_MPS):
                if along_gap<=STATIC_LOOKAHEAD_M: reasons.add('stationary_object_or_vehicle_near_path')
            elif speed is not None:
                if v is not None and v < -STOP_SPEED_MPS and along_gap<=STATIC_LOOKAHEAD_M:
                    reasons.add('possible_reversing_object_near_path')
                if along_gap<=CLOSE_GAP_M: reasons.add('very_short_approximate_following_clearance')
                elif along_gap<=CLOSE_HEADWAY_S*speed:
                    cues.add('short_approximate_following_clearance')
                    if closing is not None and closing>=CLOSING_RATE_MPS: reasons.add('short_clearance_and_closing')
                # Closing range is only a proxy, not TTC or bumper-gap rate.
                if closing is not None and closing>=CLOSING_RATE_MPS and along_gap<=max(CLOSING_GAP_M,CLOSING_LOOKAHEAD_S*speed):
                    reasons.add('closing_on_path_near_vehicle')
                if v is not None and abs(angle_diff(yaw,proj[2]))>=math.radians(100) and along_gap<=STATIC_LOOKAHEAD_M:
                    reasons.add('opposing_or_crossing_motion_near_path')
        # Constant speed, constant actor heading; ego follows local route.
        # Skip distant objects that cannot reach the inflated vehicle in the short horizon.
        if speed is not None and v is not None and seg and d<=speed*PREDICT_SECONDS+abs(v)*PREDICT_SECONDS+math.hypot(*es)+math.hypot(*ex)+PREDICT_MARGIN_M:
            for j in range(1,round(PREDICT_SECONDS/PREDICT_STEP_S)+1):
                t=j*PREDICT_STEP_S; pose=path_pose(seg,speed*t)
                if pose is None: break
                ep,eh=pose; ap=(x+v*t*math.cos(yaw),y+v*t*math.sin(yaw))
                if overlap(ep,es,eh,ap,ex,yaw,PREDICT_MARGIN_M):
                    reasons.add('possible_short_horizon_vehicle_or_object_conflict'); break
    if 'map_connection_or_approach' in cues and 'braking_while_moving' in cues:
        reasons.add('braking_near_map_connection')
    if uncertain and UNKNOWN_AS_COMPLEX: reasons.add('uncertain_safety_evidence')
    return sorted(reasons),sorted(uncertain),sorted(cues)

def candidate_manifest(route,split):
    rg=index(route/'rgb',('.jpg','.jpeg','.png'))
    ms=index(route/'measurements',('.json.gz',)); bs=index(route/'boxes',('.json.gz',))
    frames={}; count=collections.Counter(); rule_counts=collections.Counter(); history={}; last_trigger=None
    hold_frames=math.ceil(HOLD_SECONDS/FRAME_DT)
    for i,p in sorted(rg.items()):
        stem=p.stem; rec={'frame_id':i,'needs_language':None,'scene_type':'unknown','reasons':[]}
        if i not in ms or i not in bs:
            rec['reasons']=['missing_'+k for k,idx in [('measurements',ms),('boxes',bs)] if i not in idx]
        else:
            try:
                m,b=read(ms[i]),read(bs[i]); old=history.get(i-HISTORY_FRAMES)
                # Load exact earlier raw frame if RGB is missing there; never cross route boundary.
                j=i-HISTORY_FRAMES
                if old is None and j in ms and j in bs:
                    try: old=(read(ms[j]),read(bs[j]))
                    except Exception: old=None
                direct,uncertain,cues=assess(m,b,*(old or (None,None)))
                history[i]=(m,b)
                if direct: last_trigger=i
                effective=list(direct)
                if not direct and last_trigger is not None and 0<i-last_trigger<=hold_frames:
                    effective.append('recent_complex_event_context')
                rec.update(needs_language=bool(effective),scene_type='complex' if effective else 'simple',reasons=effective,direct_reasons=direct,uncertainties=uncertain,context_cues=cues)
            except Exception as exc:
                rec['reasons']=['invalid_or_unreadable_inputs']; rec['error']=str(exc)[:500]
        for j in list(history):
            if j<i-HISTORY_FRAMES: del history[j]
        frames[stem]=rec; count[rec['scene_type']]+=1; rule_counts.update(rec['reasons'])
    out={'version':VERSION,'route':f'{split}/{route.name}','frame_dt_s':FRAME_DT,'config':risk_settings(),
         'counts':{'rgb':len(rg),'complex':count['complex'],'simple':count['simple'],'unknown':count['unknown']},
         'reason_counts':dict(rule_counts),'frames':frames}
    return out  # internal only; never written to disk

def risk_settings():
    keys=('FRAME_DT','HISTORY_FRAMES','HOLD_SECONDS','PATH_LOOKAHEAD_M','SHARP_TURN_DEG','JUNCTION_NEAR_M','USE_JUNCTION_RULE','ACTOR_RADIUS_M','PATH_MARGIN_M','CLOSE_GAP_M','CLOSE_HEADWAY_S','CLOSING_RATE_MPS','CLOSING_LOOKAHEAD_S','CLOSING_GAP_M','SIDE_GAP_M','PREDICT_SECONDS','PREDICT_STEP_S','PREDICT_MARGIN_M','STATIC_LOOKAHEAD_M','STRONG_DECEL_MPS2','STOP_SPEED_MPS','DUST_THRESHOLD','FOG_THRESHOLD','FOG_START_MAX_M','RAIN_THRESHOLD','NIGHT_SUN_DEG','USE_WEATHER_RULE','UNKNOWN_AS_COMPLEX')
    return {k:globals()[k] for k in keys}


# Adaptive selection (formerly 07)
HAZARDS = ('vehicle_hazard','walker_hazard','walker_close','light_hazard','stop_sign_hazard')
REFERENCES = {'vehicle_hazard':'vehicle_affecting_id','walker_hazard':'walker_affecting_id','walker_close':'walker_close_id'}
META = {'ego_car','ego_info','weather'}
# Direct reasons from 06, grouped to avoid oversampling correlated threshold toggles.
GROUPS = {
    'following': {'very_short_approximate_following_clearance','short_clearance_and_closing','closing_on_path_near_vehicle'},
    'conflict': {'possible_short_horizon_vehicle_or_object_conflict','very_close_approximate_footprints','opposing_or_crossing_motion_near_path','possible_reversing_object_near_path'},
    'lateral': {'restricted_lateral_space'},
    'obstacle': {'stationary_object_or_vehicle_near_path'},
    'pedestrian': {'nearby_pedestrian_interaction'},
    'behavior': {'braking_to_stop_or_wait','braking_with_substantial_speed_reduction','substantial_recent_deceleration','braking_near_map_connection'},
    'path': {'adjusted_travel_path','intended_lateral_route_adjustment','substantial_path_heading_change'},
    'weather': {'strong_dust_setting','dense_near_fog_setting','heavy_precipitation_setting','night_setting'},
    'uncertainty': {'uncertain_safety_evidence'},
}
CRITICAL_REASONS = {'possible_short_horizon_vehicle_or_object_conflict','very_close_approximate_footprints','nearby_pedestrian_interaction'}


def adaptive_settings():
    return {k:globals()[k] for k in ('FRAME_DT','STABLE_INTERVAL_S','EVENT_MIN_INTERVAL_S','CONFIRM_FRAMES','GEOMETRY_CLEAR_FRAMES','CRITICAL_FOLLOWUP_S','STOP_ENTER_MPS','STOP_EXIT_MPS','KEYFRAME_ACTOR_RADIUS_M','ACTOR_SWITCH_MARGIN_M')}

def groups(reasons):
    out=set()
    for r in reasons:
        if r.startswith('expert_'): continue # separately tracked with actor identity
        matched=[g for g,rs in GROUPS.items() if r in rs]
        out.update(matched or [r])  # new reasons are not silently dropped
    return tuple(sorted(out))

def nearest_stable(candidates,old):
    if not candidates: return None
    candidates.sort(key=lambda a:(a[0],a[1]))
    d,aid=candidates[0]
    old_distance=next((dist for dist,k in candidates if k==old),None)
    return old if old_distance is not None and old_distance<=d+ACTOR_SWITCH_MARGIN_M else aid

def path_distance(p,route):
    points=[(0.,0.)]+[q for q in (xy(v) for v in (route or [])) if q is not None]
    best=float('inf')
    for a,b in zip(points,points[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1]; den=dx*dx+dy*dy
        if den<=1e-9: continue
        t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den))
        best=min(best,math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy))
    return best

def state(m,b,record,old):
    if not isinstance(m,dict) or not isinstance(b,list) or not all(isinstance(a,dict) for a in b): raise ValueError('Invalid raw frame structure')
    speed=m.get('speed')
    if not num(speed) or speed<0: raise ValueError('Invalid ego speed')
    raw_reasons=record.get('direct_reasons')
    if not isinstance(raw_reasons,list) or not all(isinstance(r,str) for r in raw_reasons): raise ValueError('Missing direct_reasons; rerun 06')
    risk=groups(raw_reasons)
    stopped=(speed<STOP_EXIT_MPS if old and old['stopped'] else speed<=STOP_ENTER_MPS)
    # Active hazard flags only; stale references when flag is false do not trigger.
    active=tuple((k,str(m.get(REFERENCES[k]))) if k in REFERENCES else (k,'') for k in HAZARDS if m.get(k) is True)
    critical=tuple(sorted(set(raw_reasons)&CRITICAL_REASONS))
    # A geometric candidate is an identity cue, not a verified cause of conflict.
    ego=next((a for a in b if a.get('class')=='ego_car'),{})
    ex=xy(ego.get('extent')); half_w=ex[1] if ex else 4.; half_l=ex[0] if ex else 7.
    route=m.get('route_original') or m.get('route') or []
    lead=[]; side=[]
    for a in b:
        if a.get('class') in META or a.get('id') is None: continue
        p=xy(a.get('position')); ext=xy(a.get('extent'))
        if p is None or ext is None: continue
        x,y=p; d=math.hypot(x,y)
        if d>KEYFRAME_ACTOR_RADIUS_M: continue
        aid=str(a['id'])
        if x>0 and path_distance(p,route)<=half_w+math.hypot(*ext)+1.: lead.append((d,aid))
        if abs(x)<=half_l+math.hypot(*ext)+3 and abs(y)>1: side.append((d,aid))
    # Only track geometry identities when interaction reasons justify them.
    path_risk=bool(set(risk)&{'following','conflict','obstacle','pedestrian'})
    side_risk=bool(set(risk)&{'lateral','conflict','pedestrian'})
    lead_id=nearest_stable(lead,old['lead'] if old else None) if path_risk else None
    side_id=nearest_stable(side,old['side'] if old else None) if side_risk else None
    braking=m.get('brake') is True or m.get('control_brake') is True
    target=m.get('target_speed')
    waiting=braking and num(target) and target<=STOP_ENTER_MPS
    speed_ref=m.get('speed_reduced_by_obj_id') if path_risk or side_risk or active else None
    return dict(active=active,critical=critical,stopped=stopped,waiting=waiting,risk=risk,lead=lead_id,side=side_id,
                speed_ref=str(speed_ref) if speed_ref is not None else None,command=m.get('command'),adjusted=m.get('changed_route') is True)

def critical_change(a,b):
    # Preserve explicit hazard/actor transitions, latched geometric conflict changes and stop/restart.
    causes=[]
    for k,name in [('active','active_hazard_or_referenced_vehicle_changed'),('critical','critical_geometric_risk_changed'),('stopped','ego_stop_or_restart')]:
        if a[k]!=b[k]: causes.append(name)
    return causes

def ordinary_key(s):
    return tuple(s[k] for k in ('risk','lead','side','speed_ref','command','adjusted','waiting'))


def adaptive_select(route,split,source):
    rel=f'{split}/{route.name}'
    rgb=index(route/'rgb',('.jpg','.jpeg','.png')); ms=index(route/'measurements',('.json.gz',)); bs=index(route/'boxes',('.json.gz',))
    records=source.get('frames')
    if not isinstance(records,dict) or set(records)!={p.stem for p in rgb.values()}: raise ValueError(f'{rel}: manifest RGB mismatch')
    if not rgb: raise ValueError(f'{rel}: no RGB samples')
    if source['counts']['unknown']:
        bad=[stem for stem,r in records.items() if r['scene_type']=='unknown']
        raise ValueError(f'{rel}: {len(bad)} unreadable or missing frames; repair first: {bad[:10]}')
    counts=collections.Counter(); reasons=collections.Counter(); frames={}
    stable=round(STABLE_INTERVAL_S/FRAME_DT); minimum=round(EVENT_MIN_INTERVAL_S/FRAME_DT); follow=round(CRITICAL_FOLLOWUP_S/FRAME_DT)
    last=None; last_state=None; old=None; prev_i=None; pending=None; pending_n=0; follow_due=None; geometry_clear={}
    for i,p in sorted(rgb.items()):
        r=records[p.stem]; scene=r.get('scene_type'); flag=r.get('needs_language')
        if type(r.get('frame_id')) is not int or r['frame_id']!=i or not ((scene=='complex' and flag is True) or (scene=='simple' and flag is False) or (scene=='unknown' and flag is None and 'needs_language' in r)):
            raise ValueError(f'{rel}: invalid complexity record {p.stem}')
        counts[scene]+=1
        item=dict(frame_id=i,scene_type=scene,needs_language=flag,language_keyframe=False if scene!='unknown' else None,selection_reasons=[])
        if scene=='unknown':
            item['language_supervision']='unknown'
        elif i not in ms or i not in bs:
            raise ValueError(f'{rel}: synchronized frame missing {p.stem}')
        if scene=='simple': item['language_supervision']='action_only_simple'
        if scene!='complex':
            last=last_state=old=pending=follow_due=None; pending_n=0; geometry_clear={}; prev_i=i
            frames[p.stem]=item; continue
        if prev_i is None or i!=prev_i+1:
            last=last_state=old=pending=follow_due=None; pending_n=0; geometry_clear={}
        # Read complex raw frames only; malformed data is an error, not silently skipped.
        s=state(read(ms[i]),read(bs[i]),r,old)
        # Latch each geometric risk independently: onset is immediate; release requires
        # consecutive absent frames. Explicit expert hazards remain unfiltered.
        current=set(s['critical'])
        for reason in CRITICAL_REASONS:
            if reason in current: geometry_clear[reason]=0
            elif reason in geometry_clear:
                geometry_clear[reason]+=1
                if geometry_clear[reason]<GEOMETRY_CLEAR_FRAMES: current.add(reason)
                else: del geometry_clear[reason]
        s['critical_raw']=s['critical']
        s['critical']=tuple(sorted(current))
        why=[]
        if last is None:
            why.append('complex_episode_start')
            if s['active'] or s['waiting']: follow_due=i+follow
        else:
            cc=critical_change(old,s)
            if cc:
                why.extend(cc)
                # Follow-up is reserved for explicit newly active/changed hazards or
                # stopping, not every threshold crossing of the geometric proxy.
                if (s['active'] and s['active']!=old['active']) or (s['stopped'] and not old['stopped']):
                    follow_due=i+follow
            key=ordinary_key(s)
            if key==ordinary_key(last_state): pending=None; pending_n=0
            elif key==pending: pending_n+=1
            else: pending=key; pending_n=1
            if pending_n>=CONFIRM_FRAMES and i-last>=minimum: why.append('confirmed_interaction_or_route_change')
            if follow_due is not None and i>=follow_due:
                if i-last>=minimum: why.append('critical_transition_followup')
                follow_due=None
            if i-last>=stable: why.append('periodic_complex_context')
        if why:
            item.update(language_keyframe=True,language_supervision='generate',selection_reasons=why)
            last=i; last_state=s; pending=None; pending_n=0
            counts['keyframes']+=1; reasons.update(why)
        else:
            item['language_supervision']='action_only_complex_nonkeyframe'
        # Store compact selection evidence, not language targets, for auditing.
        item['state']=s
        frames[p.stem]=item; old=s; prev_i=i
    for k in ('complex','simple','unknown'):
        if source.get('counts',{}).get(k)!=counts[k]: raise ValueError(f'{rel}: source count mismatch: {k}')
    if source.get('counts',{}).get('rgb')!=len(rgb): raise ValueError(f'{rel}: source RGB count mismatch')
    # Only the final binary labels survive serialization. No candidate or keyframe class is exposed.
    final_frames={}
    for stem,item in frames.items():
        chosen=item['language_keyframe'] is True
        final_frames[stem]=dict(frame_id=item['frame_id'],scene_type='complex' if chosen else 'simple',
                                needs_language=chosen,reasons=item['selection_reasons'] if chosen else [])
    n=len(rgb); selected=counts['keyframes']
    output=dict(version=VERSION,route=rel,frame_dt_s=FRAME_DT,
        config=dict(risk_gate=risk_settings(),adaptive_selection=adaptive_settings()),
        counts=dict(rgb=n,complex=selected,simple=n-selected),reason_counts=dict(reasons),frames=final_frames)
    return output,reasons


def legacy_matches(route,output):
    path=route/LEGACY_KEYFRAME_FILE
    if not path.exists(): return False
    legacy=json.loads(path.read_text(encoding='utf-8'))
    records=legacy.get('frames')
    if (legacy.get('version')!=LEGACY_KEYFRAME_VERSION or legacy.get('route')!=output['route'] or
        not num(legacy.get('frame_dt_s')) or not math.isclose(legacy['frame_dt_s'],FRAME_DT) or
        not isinstance(records,dict) or set(records)!=set(output['frames'])):
        raise ValueError(f'{path}: legacy file not recognized; preserved. Set REMOVE_LEGACY_KEYFRAME_FILE=False to keep it.')
    for stem,rec in output['frames'].items():
        old=records[stem]
        if (old.get('frame_id')!=rec['frame_id'] or type(old.get('language_keyframe')) is not bool or
            old['language_keyframe'] is not rec['needs_language']):
            raise ValueError(f'{path}: old selection differs at {stem}; preserved. Check raw data/config or set REMOVE_LEGACY_KEYFRAME_FILE=False.')
    return True


def select_route(route,split):
    source=candidate_manifest(route,split)
    output,reasons=adaptive_select(route,split,source)
    cleanup=REMOVE_LEGACY_KEYFRAME_FILE and legacy_matches(route,output)
    atomic_json(route/MANIFEST_NAME,output)
    if cleanup:
        (route/LEGACY_KEYFRAME_FILE).unlink()
    return output['counts'],reasons


def main():
    if FRAME_DT<=0 or HISTORY_FRAMES<1 or PREDICT_STEP_S<=0 or PREDICT_SECONDS<0 or HOLD_SECONDS<0:
        raise ValueError('Invalid risk time configuration')
    if not (STABLE_INTERVAL_S>=EVENT_MIN_INTERVAL_S>0 and CRITICAL_FOLLOWUP_S>=EVENT_MIN_INTERVAL_S and CONFIRM_FRAMES>=1 and GEOMETRY_CLEAR_FRAMES>=1 and STOP_EXIT_MPS>STOP_ENTER_MPS>=0):
        raise ValueError('Invalid adaptive configuration')
    if any(not math.isclose(round(v/FRAME_DT)*FRAME_DT,v) for v in (STABLE_INTERVAL_S,EVENT_MIN_INTERVAL_S,CRITICAL_FOLLOWUP_S)):
        raise ValueError('Intervals must be integer frame multiples')
    if not SPLITS or len(set(SPLITS))!=len(SPLITS) or any(s not in ('train','val') for s in SPLITS):
        raise ValueError('Invalid splits')
    total=collections.Counter(); reasons=collections.Counter(); start=time.monotonic(); failures=[]
    for split in SPLITS:
        base=DATASET_ROOT/split
        if not base.is_dir(): raise FileNotFoundError(base)
        routes=sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith('.'))
        if MAX_ROUTES_PER_SPLIT is not None: routes=routes[:MAX_ROUTES_PER_SPLIT]
        if not routes: raise ValueError(f'No routes: {base}')
        sub=collections.Counter()
        for j,r in enumerate(routes,1):
            try: c,why=select_route(r,split)
            except Exception as e:
                failures.append(f'{split}/{r.name}: {e}'); print('FAILED:',failures[-1],flush=True); continue
            sub.update(c); reasons.update(why)
            print(f'[{split} {j}/{len(routes)}] {r.name}: RGB={c["rgb"]:,}, complex={c["complex"]:,}, simple={c["simple"]:,}',flush=True)
        total.update(sub); print(f'{split}: {dict(sub)}',flush=True)
    print('\nSUMMARY (successful routes):',dict(total),flush=True)
    print('Selection reason counts (overlap):',dict(reasons),flush=True)
    if total['rgb']: print(f'Complex / RGB: {total["complex"]/total["rgb"]:.2%}')
    if ESTIMATED_GOODPUT>0: print(f'Estimated Qwen days: {total["complex"]/ESTIMATED_GOODPUT/86400:.2f}')
    print(f'Selection time: {time.monotonic()-start:.2f}s; failed routes: {len(failures)}')
    if failures: raise SystemExit(1)

if __name__=='__main__': main()
