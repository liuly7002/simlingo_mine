"""Production mine-language annotation: train/val, binary complex scenes only.
Standalone; edit configuration below. Uses original V4 prompts, evidence and lexical QC.
No intermediate context, BEV, future trajectory or annotation-config files are written.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import base64
import gzip
import hashlib
import json
import math
import mimetypes
import re
import time
from datetime import datetime, timezone
import numpy as np

# ==================== 配置（不需要命令行参数） ====================
ROOT = Path('/media/kemove/8T/ll/2')
DATASET_ROOT = ROOT / 'datasets'
SPLITS = ('train', 'val')  # 两个数据集均完整处理；可改为 ('train',) 或 ('val',)
API_BASE = 'http://127.0.0.1:8000/v1'
API_KEY = 'EMPTY'
MODEL_NAME = 'qwen-teacher'
FRAME_DT = 0.25           # 秒；须与实际采集频率一致
HISTORY_IMAGES = 4
HISTORY_STRIDE = 2         # 4 Hz 时，历史图像间隔 0.5 s
HISTORY_LOOKBACK_FRAMES = 2
OBJECT_RADIUS = 80.0
MAX_OBJECTS = 20
ROUTE_SAMPLE_STRIDE = 4
MAX_OTHER_ACTORS = 8
NEAR_RADIUS_M = 30.0
PATH_RADIUS_MARGIN_M = 1.0
RANGE_TREND_DEADBAND_MPS = 0.30
SPEED_SIMILAR_DEADBAND_MPS = 0.50
REVIEW_ACTIVE_HAZARDS = True
USE_OFFLINE_EXPERT = True
HAUL_TRUCK_TYPE_IDS = ('vehicle.190.190', 'vehicle.cam.cam', 'vehicle.cat.cat')
TEMPERATURE = 0.0
MAX_TOKENS = 768
TIMEOUT_S = 300
MAX_ATTEMPTS = 3
# 性能参数；不会改变 Prompt 或标签配置哈希。
CONCURRENT_REQUESTS = 4  # 与服务端一致
BENCHMARK_ONLY = False    # 正式写入；True 为只测试，不写标签
BENCHMARK_FRAMES = 192   # 全部测试预算
BENCHMARK_PER_ROUTE = 64 # 每路线测试上限；跨路线累计
COMPLEXITY_MANIFEST = "scene_complexity.json"
EXPECTED_COMPLEXITY_VERSION = "mine-complexity-binary-v2"
RETRY_DELAY_S = 2
OVERWRITE = False        # False: 验证并跳过有效的已有标签；不覆盖配置不一致的文件
# 两项默认 None: 全部路线、全部同步帧。仅用于小规模试运行时限制数量。
MAX_ROUTES_PER_SPLIT = None
MAX_FRAMES_PER_ROUTE = None
# 失败日志集中保存在数据目录之外，仅有失败时才创建；不写路线内的 errors/。
ERROR_LOG = ROOT / 'logs' / 'language_annotation_failures.jsonl'
MAX_CONSECUTIVE_API_FAILURES = 3  # 连续 API 请求故障时停止，防止服务退出后盲目遍历
PIPELINE_VERSION = 'mine-v4-production-1'
# ===============================================================

SYSTEM_PROMPT = """Write natural, concise English driving supervision for an autonomous haul truck on an unstructured open-pit mine haul road. Write from the perspective of a driver assessing the current physical environment, not a researcher describing the annotation pipeline.
OUTPUT DOMAIN: Use haul-road vocabulary: haul truck, vehicle, pedestrian or worker when supported, obstacle, intended travel path, road edge, available driving space, following distance, lateral clearance, controlled speed, yielding and waiting. Use 'vehicle' if the type is uncertain. Do not introduce lanes, lane markings, lane position, lane changes, traffic lights, stop signs, crosswalks or other urban-road concepts, including statements that such infrastructure is absent. Describe route following as keeping to the intended haul-road path. A road junction or bend is allowed only when supported; a navigation instruction does not prove the road is straight. Do not invent terrain, grade, weather, road edges, load, friction, traction, stopping distance or stability risks.
PRIVATE EVIDENCE: The accompanying notes are aids for your reasoning, not language targets. Never mention their source, labels, identifiers, data availability, confidence rules, expert decisions or internal checks in any of the four text fields. Describe the physical situation instead. For example, a nearby truck approaching from the left is a potential conflict; do not explain that a warning or internal reference selected it. If clearance is uncertain, say that physical clearance is not established, without discussing records or lists. Do not infer camera visibility from auxiliary information. Do not claim to see an object outside the camera view. Do not infer free space or safety from the absence of a reported warning.
Use the current image for scene appearance and previous images for temporal context. Give special attention to the vehicle or obstacle identified as the primary safety concern in the notes; describe its actual position and motion in risk_assessment and driving_reasoning. Do not substitute a different forward vehicle for a side/rear vehicle. Distinguish leading traffic from nearby side traffic. Respect the direction of observed distance change (decreasing, increasing or approximately unchanged) and the stated speed relation. Vehicle reference-point distances and their trends are not physical bumper clearance, a collision prediction or proof of a safe following gap. A vehicle near the intended path is not necessarily a confirmed leader. Do not claim a collision is inevitable or that a path is clear without evidence.
Use current recorded driving behavior only as a consistency cue, not a command to copy or proof of safety. For a moving haul truck with similar-speed traffic, controlled following and monitoring clearance may be appropriate; do not automatically slow merely because another vehicle exists. If the truck is nearly stopped and a nearby vehicle may conflict with its path, consider staying stopped until the conflict is resolved. Slow or stop when the evidence supports it; do not recommend passing without established clearance. If observations and recorded behavior conflict, acknowledge physical uncertainty and set requires_review to true. Do not output exact control values or waypoints, future events or internal explanations.
Each field must add distinct content: scene_description describes current road and relevant traffic; risk_assessment identifies physical risks and uncertainties; driving_reasoning connects motion, clearance and risk to a suitable behavior; driving_decision gives one short actionable instruction. Prefer 'the truck ahead is moving away' or 'the distance to the truck is decreasing' rather than technical range terminology. Do not claim no risk solely from a stable or increasing distance. Keep the language natural, scene-specific and free of boilerplate.
Return exactly one JSON object with keys scene_description, risk_assessment, driving_reasoning, driving_decision (one or two concise sentences each), and requires_review (JSON boolean). No Markdown. The review boolean is for offline quality control only."""

FIELDS = ('scene_description','risk_assessment','driving_reasoning','driving_decision')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:return json.load(f)

def frame_map(folder,suffix):
    return {int(p.name[:-len(suffix)]):p for p in folder.glob('*'+suffix) if p.name[:-len(suffix)].isdigit()}

def pick(d,keys):return {k:d.get(k) for k in keys}

def round_values(x):
    if isinstance(x,float):return round(x,3) if math.isfinite(x) else None
    if isinstance(x,list):return [round_values(a) for a in x]
    if isinstance(x,dict):return {k:round_values(v) for k,v in x.items()}
    return x

def route_sample(route):
    if not route:return []
    out=route[::ROUTE_SAMPLE_STRIDE]
    if out[-1]!=route[-1]:out.append(route[-1])
    return out

def route_distance(pos,route):
    # Distance from actor origin to polyline, NOT bounding-box clearance or collision risk.
    r=np.asarray([[0.,0.]]+list(route or []),float); p=np.asarray(pos[:2],float)
    if len(r)<2:return None
    a,b=r[:-1],r[1:]; v=b-a; den=np.sum(v*v,axis=1)
    t=np.clip(np.divide(np.sum((p-a)*v,axis=1),den,out=np.zeros_like(den),where=den>0),0,1)
    return float(np.min(np.linalg.norm(p-(a+t[:,None]*v),axis=1)))

def make_context(m,boxes,previous_m=None):
    ego=next((x for x in boxes if x.get('class')=='ego_car'),{})
    info=next((x for x in boxes if x.get('class')=='ego_info'),{})
    weather=next((x for x in boxes if x.get('class')=='weather'),{})
    hazard_ids={m.get(k) for k in ('speed_reduced_by_obj_id','vehicle_affecting_id','walker_affecting_id','walker_close_id')}
    hazard_ids.update(info.get(f'affects_ego_{d}') for d in (10,15,20,40));hazard_ids.discard(None)
    actors=[]
    for b in boxes:
        if b.get('class') in ('ego_car','ego_info','weather'):continue
        p=b.get('position'); dist=b.get('distance'); ref=b.get('id') in hazard_ids
        if not isinstance(p,list) or len(p)<2 or not all(number(x) for x in p[:2]):continue
        if not ref and (not number(dist) or dist<0 or dist>OBJECT_RADIUS):continue
        actor=pick(b,('class','id','type_id','base_type','position','distance','yaw','speed','num_points','extent','same_road_as_ego','same_direction_as_ego','lane_relative_to_ego','state','affects_ego'))
        actor['expert_referenced']=ref
        actor['extent_is_half_size']=True if b.get('extent') is not None else None
        actor['center_to_original_route_m']=route_distance(p,m.get('route_original'))
        actor['center_to_adjusted_route_m']=route_distance(p,m.get('route'))
        # The CARLA actor origin is not always its bounding-box geometric center.
        if abs(p[1])<1.:actor['relative_side']='center'
        else:actor['relative_side']='right' if p[1]>0 else 'left'
        actor['relative_longitudinal']='ahead' if p[0]>0 else 'behind_or_alongside'
        actors.append(actor)
    actors.sort(key=lambda a:(not a['expert_referenced'],a['center_to_original_route_m'] if a['center_to_original_route_m'] is not None else float('inf'),a['distance'] if a['distance'] is not None else float('inf')))
    refs=[a for a in actors if a['expert_referenced']]; ordinary=[a for a in actors if not a['expert_referenced']]
    selected=refs+ordinary[:MAX_OBJECTS]
    dimensions=[2*x for x in ego['extent']] if ego.get('extent') else None
    acceleration=(m['speed']-previous_m['speed'])/FRAME_DT if previous_m is not None and number(previous_m.get('speed')) else None
    result={
        'coordinate_system':'CARLA ego frame, x forward, y right, z up; m, m/s, rad. Positions are actor origins, extent is half-size.',
        'ego_state':{'speed_mps':m.get('speed'),'backward_speed_difference_mps2':acceleration,'vehicle_full_dimensions_xyz_m':dimensions,'map_speed_limit_mps':m.get('speed_limit')},
        'navigation':{'command_raw':m.get('command'),'command_name':{1:'left',2:'right',3:'straight',4:'lane_follow',5:'change_lane_left',6:'change_lane_right'}.get(m.get('command'),'unknown'),'next_command_raw':m.get('next_command'),'target_point_xy_m':m.get('target_point'),'next_target_point_xy_m':m.get('target_point_next'),'original_route_xy_m':route_sample(m.get('route_original')),'route_is_spatial_not_time_sampled':True},
        'objects_simulator_ground_truth':selected,'objects_eligible_count':len(actors),'objects_omitted_count':len(actors)-len(selected),'referenced_actor_ids_missing_from_selected_boxes':sorted(hazard_ids-{a['id'] for a in selected if a['id'] is not None}, key=str),
        'map_road_information':pick(info,('ego_lane','left_lanes','right_lanes','num_lanes_same_direction','num_lanes_opposite_direction','distance_to_junction','is_in_junction','is_intersection','shoulder_left','shoulder_right','traffic_light_state','lane_change_str')),
        'weather_simulator_parameters':pick(weather,('cloudiness','dust_storm','fog_density','fog_distance','precipitation','precipitation_deposits','sun_altitude_angle','wetness','wind_intensity')),
        'expert_hazard_indicators':{**pick(m,('vehicle_hazard','vehicle_affecting_id','walker_hazard','walker_affecting_id','walker_close','light_hazard','stop_sign_hazard','speed_reduced_by_obj_type','speed_reduced_by_obj_id','speed_reduced_by_obj_distance')),'map_vehicle_obstacle_checks':{str(d):pick(info,(f'hazard_detected_{d}',f'affects_ego_{d}')) for d in (10,15,20,40)}},
        'expert_current_behavior':{'target_speed_mps':m.get('target_speed'),'changed_route':m.get('changed_route'),'adjusted_route_xy_m':route_sample(m.get('route')),'steer_normalized':m.get('steer'),'throttle_normalized':m.get('throttle'),'brake_flag':m.get('brake'),'control_brake_flag':m.get('control_brake')},
        'evidence_notes':['Simulator boxes can include occluded actors; LiDAR point count is not proof of camera visibility.','Map lane geometry is not proof of physical road boundary or traversability.','Expert flags are heuristic outputs, not proof of safety. Actor-to-route distance is not free clearance.','Weather parameters are simulator settings, not direct measurements of friction or stopping distance.']}
    return round_values(result)



def image_part(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    mime = mimetypes.guess_type(str(path))[0]
    if mime not in ('image/jpeg', 'image/png'):
        raise ValueError(f'Unsupported image type: {path}')
    return {'type':'image_url','image_url':{'url':f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')}}


def text_part(value):
    return {'type':'text','text':value}


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def rnd(v):
    return round(v, 2) if number(v) else None


def compact_evidence(ctx, previous=None):
    c = ctx['current_annotation_evidence']
    offline = ctx['offline_expert_only'] if USE_OFFLINE_EXPERT else {}
    h = offline.get('expert_hazard_indicators', {})
    b = offline.get('expert_current_behavior', {})
    ego = c['ego_state']; nav = c['navigation']; road = c['map_road_information']
    dims = ego.get('vehicle_full_dimensions_xyz_m')
    half_w = dims[1]/2 if dims and number(dims[1]) else None
    half_l = dims[0]/2 if dims and number(dims[0]) else None
    speed = ego.get('speed_mps')
    old = {} if previous is None else {a['id']: a for a in previous['current_annotation_evidence']['objects_simulator_ground_truth'] if a.get('id') is not None}
    dt = None if previous is None else (ctx['frame_id']-previous['frame_id'])*FRAME_DT
    refs = {}
    for key in ('vehicle_affecting_id','walker_affecting_id','speed_reduced_by_obj_id'):
        aid = h.get(key)
        if aid is not None: refs.setdefault(aid, []).append(key)
    actors = []
    for a in c['objects_simulator_ground_truth']:
        x,y = a['position'][:2]; aid=a.get('id'); ext=a.get('extent'); yaw=a.get('yaw'); v=a.get('speed')
        distance=math.hypot(x,y)
        d=a.get('center_to_original_route_m')
        # Conservative circumscribed-radius proximity screen; NOT actual swept footprint or clearance.
        bound=math.hypot(ext[0],ext[1]) if ext and all(number(k) for k in ext[:2]) and len(ext)>=2 else None
        near_path = (d <= half_w + bound + PATH_RADIUS_MARGIN_M) if all(number(k) for k in (d,half_w,bound)) else None
        along = 'ahead' if x>(half_l if half_l is not None else 0) else ('behind' if x<-(half_l if half_l is not None else 0) else 'alongside longitudinal band')
        side = 'left' if y < -1 else ('right' if y > 1 else 'near ego heading axis')
        # Project actor speed onto ego forward axis; assumes velocity roughly along actor heading.
        dv = v*math.cos(yaw)-speed if all(number(k) for k in (v,yaw,speed)) and a.get('class') in ('car','walker') else None
        rate=None
        if aid in old and dt and dt>0:
            op=old[aid]['position']; rate=(distance-math.hypot(*op[:2]))/dt
        reasons=refs.get(aid,[])
        if USE_OFFLINE_EXPERT and a.get('expert_referenced') and not reasons: reasons=['other expert/map reference']
        record={'actor_id_for_reference_only':aid,'class':a.get('class'),'type_id':a.get('type_id'),
                'position_xy_m':[rnd(x),rnd(y)],'location':f'{along}; {side}',
                'horizontal_origin_range_m':rnd(distance),'speed_mps':rnd(v),'relative_heading_deg':rnd(math.degrees(yaw)) if number(yaw) else None,
                'approx_actor_minus_ego_forward_speed_mps':rnd(dv),
                'observed_origin_range_rate_mps_positive_opening':rnd(rate),
                'origin_to_original_path_m':rnd(d),'origin_to_adjusted_path_m':rnd(a.get('center_to_adjusted_route_m')) if USE_OFFLINE_EXPERT else None,
                'near_original_path_candidate':near_path,'extent_half_xyz_m':ext,'lidar_hits':a.get('num_points'),
                'signal_state':a.get('state'),'affects_ego':a.get('affects_ego'),'expert_references':reasons}
        actors.append((record,bool(reasons),bool(near_path),distance,x))
    # Always keep references, path-near actors ahead, close actors on either side/rear, then nearest remaining.
    actors.sort(key=lambda t:(not t[1], not(t[2] and t[4]>0 and t[3]<=NEAR_RADIUS_M),not(t[3]<=NEAR_RADIUS_M),not(t[2] and t[4]>0),t[3]))
    keep=[t[0] for t in actors if t[1]]+[t[0] for t in actors if not t[1]][:MAX_OTHER_ACTORS]
    current={'ego':ego,'navigation':{'command':nav.get('command_name'),'target_xy_m':nav.get('target_point_xy_m'),
                  'original_path_sample_xy_m':nav.get('original_route_xy_m',[])[0::2]},
             'actors':keep,'actors_not_in_compact_list':len(actors)-len(keep)+c.get('objects_omitted_count',0),
             'map':{'ego_lane':road.get('ego_lane'),'distance_to_junction_m':road.get('distance_to_junction'),'is_in_junction':road.get('is_in_junction')},
             'weather_settings':{k:c['weather_simulator_parameters'].get(k) for k in ('cloudiness','dust_storm','fog_density','fog_distance','precipitation','wetness','sun_altitude_angle')},
             'notes':'x forward, y right; actor origins not geometric centers or clearance. Negative range rate = observed approaching, positive = opening; forward speed difference is approximate, not a path-relative closing rate. Null = unknown. Actor list is not exhaustive; absent actors do not establish free space.'}
    expert={}
    if USE_OFFLINE_EXPERT:
        expert={'current_target_speed_mps':b.get('target_speed_mps'),'target_minus_current_mps':rnd(b['target_speed_mps']-speed) if number(b.get('target_speed_mps')) and number(speed) else None,
                'brake':b.get('brake_flag'),'route_changed':b.get('changed_route'),'hazard_flags':{k:h.get(k) for k in ('vehicle_hazard','walker_hazard','walker_close','light_hazard','stop_sign_hazard')},
                'referenced_actor_ids_missing':c.get('referenced_actor_ids_missing_from_selected_boxes',[]),
                'references':refs}
    return {'current':current,'offline_expert':expert}


def priority_evidence(compact):
    """V4: retain V3 selection, ranking and motion calculations; use mine-driving language."""
    c=compact['current']; e=compact['offline_expert']; actors=c['actors']
    ego=c['ego']; speed=ego.get('speed_mps')
    active=[k for k,v in e.get('hazard_flags',{}).items() if v is True]
    active_ref_names=set()
    if 'vehicle_hazard' in active: active_ref_names.add('vehicle_affecting_id')
    if 'walker_hazard' in active: active_ref_names.add('walker_affecting_id')
    hazard_actors=[a for a in actors if active_ref_names.intersection(a.get('expert_references',[]))]
    path_candidates=[a for a in actors if a.get('near_original_path_candidate') is True
                     and a.get('class') in ('car','walker','static')
                     and a.get('location','').startswith('ahead')]
    lead=min(path_candidates,key=lambda a:a['horizontal_origin_range_m'],default=None)
    adjacent=[a for a in actors if a.get('location','').startswith('alongside') and a.get('class') in ('car','walker')]
    near_adj=min(adjacent,key=lambda a:a['horizontal_origin_range_m'],default=None)
    def fmt(v): return f'{v:.2f}' if number(v) else 'unknown'
    def motion(v):
        if not number(v): return 'the distance trend is unknown'
        if v < -RANGE_TREND_DEADBAND_MPS: return 'the distance between reference points is decreasing'
        if v > RANGE_TREND_DEADBAND_MPS: return 'the distance between reference points is increasing'
        return 'the distance between reference points is approximately unchanged'
    def describe(a,i):
        v=a.get('speed_mps'); diff=v-speed if number(v) and number(speed) else None
        compare=('speed relation unknown' if diff is None else
                 'faster than the ego truck' if diff>SPEED_SIMILAR_DEADBAND_MPS else
                 'slower than the ego truck' if diff<-SPEED_SIMILAR_DEADBAND_MPS else 'similar speed magnitude to the ego truck')
        rate=a.get('observed_origin_range_rate_mps_positive_opening')
        xy=a.get('position_xy_m') or [None,None]
        cls=a.get('class'); type_id=a.get('type_id')
        kind=('haul truck' if cls=='car' and type_id in HAUL_TRUCK_TYPE_IDS else
              'vehicle' if cls=='car' else 'pedestrian' if cls=='walker' else
              'stationary object' if cls=='static' else 'object of uncertain type')
        location=a.get('location','unknown').replace('alongside longitudinal band','alongside').replace('; ', ', ')
        path=('near the intended path' if a.get('near_original_path_candidate') is True else
              'not near the intended path by the available geometric check' if a.get('near_original_path_candidate') is False else
              'relationship to the intended path is uncertain')
        roles=[]
        if a in hazard_actors: roles.append('PRIMARY SAFETY CONCERN: evaluate its actual motion and possible conflict first')
        if a is lead: roles.append('nearest object ahead near the intended path; not necessarily a confirmed leader')
        if a is near_adj: roles.append('nearest alongside vehicle or pedestrian')
        if 'speed_reduced_by_obj_id' in a.get('expert_references',[]):
            roles.append('relevant to the current driving speed' if a in hazard_actors else 'relevant to the current driving speed; not by itself an urgent conflict')
        role='; '.join(roles) if roles else 'surrounding vehicle, pedestrian or object'
        return (f'{kind.capitalize()} {i} ({role}): {location}, x={fmt(xy[0])} m, y={fmt(xy[1])} m; '
                f'reference-point distance={fmt(a.get("horizontal_origin_range_m"))} m; '
                f'speed={fmt(v)} m/s ({compare}); relative heading={fmt(a.get("relative_heading_deg"))} deg; '
                f'{motion(rate)} ({fmt(rate)} m/s); {path} '
                f'(reference-point to intended path={fmt(a.get("origin_to_original_path_m"))} m); '
                f'half-dimensions={a.get("extent_half_xyz_m")} m.')
    ordered=[]
    for a in hazard_actors+[lead,near_adj]+actors:
        if a is not None and a not in ordered: ordered.append(a)
    command={'lane_follow':'follow the intended haul-road path','straight':'continue along the intended path',
             'left':'take the intended route to the left','right':'take the intended route to the right',
             'change_lane_left':'intended lateral route adjustment to the left',
             'change_lane_right':'intended lateral route adjustment to the right'}.get(c['navigation'].get('command'),'direction not established')
    lines=['PRIVATE DRIVING NOTES — use the physical facts, not the note wording, in the final label. '
           'X forward, Y right. Reference-point distances are not physical clearance. '
           'These notes do not establish complete free space or camera visibility.',
           f'Ego haul truck speed={fmt(speed)} m/s; full dimensions={ego.get("vehicle_full_dimensions_xyz_m")} m; '
           f'route speed guidance (not a proven safe speed)={fmt(ego.get("map_speed_limit_mps"))} m/s; intended travel direction: {command}.']
    if USE_OFFLINE_EXPERT and e:
        brake=e.get('brake'); brake_text='braking engaged' if brake is True else 'braking not engaged' if brake is False else 'braking state unknown'
        lines.append(f'Current recorded driving behavior, for consistency only: target speed={fmt(e.get("current_target_speed_mps"))} m/s; {brake_text}.')
    if hazard_actors:
        lines.append('Pay particular attention to the primary safety concern below, even if a different vehicle ahead is moving away. Assess the physical conflict without assuming collision.')
    if active and not hazard_actors:
        lines.append('The driving situation warrants additional caution; the precise physical cause has not been established. Do not invent one; review if unresolved.')
    if e.get('referenced_actor_ids_missing'):
        lines.append('Some relevant circumstances cannot be established; review unresolved safety uncertainty.')
    lines.extend(describe(a,i) for i,a in enumerate(ordered,1))
    if c.get('map',{}).get('is_in_junction') is True:
        lines.append('The planned route is at a road connection; use the images to establish its actual physical geometry.')
    lines.append('Intended travel path samples in metres (geometry guidance only, not actual road edges): '+json.dumps(c['navigation'].get('original_path_sample_xy_m'),separators=(',',':')))
    # Do not send map lane topology, simulator IDs/class labels, LiDAR counts, raw references or future trajectory.
    # Keep them unchanged in compact_evidence for offline audit and review.
    weather=c.get('weather_settings',{})
    weather_names={'cloudiness':'cloud cover','dust_storm':'airborne dust','fog_density':'fog density','fog_distance':'fog distance (m)',
                   'precipitation':'precipitation','wetness':'surface wetness','sun_altitude_angle':'sun elevation (deg)'}
    weather_text='; '.join(f'{name}={fmt(weather.get(k))}' for k,name in weather_names.items() if number(weather.get(k)))
    if weather_text:
        lines.append('Weather context (indicative values only, not measured friction or visibility): '+weather_text+'.')
    return '\n'.join(lines)


def deterministic_review_reasons(compact):
    e=compact['offline_expert']; reasons=[]
    if e.get('referenced_actor_ids_missing'):
        reasons.append('missing_referenced_actor')
    if REVIEW_ACTIVE_HAZARDS:
        reasons.extend('pilot_review_active_'+k for k,v in e.get('hazard_flags',{}).items() if v is True)
    return reasons


# Conservative lexical guard for this unstructured-road dataset. Natural physical hazards,
# road junctions, road edges and pedestrians are deliberately not banned.
LANGUAGE_RULES = (
    ('internal_object_term', r'\b(?:actors?|actor[- ]?ids?|traffic participants?|participants?|road users? id)\b'),
    ('internal_annotation_term', r'\b(?:experts?|autopilot|carla|simulators?|simulation|simulated|metadata|ground[- ]truth|privileged information|annotation|annotators?|teacher|student model|model outputs?|heuristics?|reference[- ]?ids?|data fields?|data sources?|sensor data|lidar hits|bounding boxes?|observations list|private notes|recorded driving behavior|internal checks?|internal references?|vehicle[- ]id|truck[- ]id|(?:haul[- ]truck|truck|vehicle|object)\s*#?\d+)\b'),
    ('internal_safety_term', r'\b(?:hazard[- ]?flags?|(?:no|lack of|absence of)[- ]active[- ]hazards?|hazard[- ]referenced|safety[- ]flags?|brake[- ]flags?|risk[- ]flags?|warning[- ]flags?|no (?:active )?flags?|flags? (?:are|is|were|was|indicate|suggest)|vehicle_hazard|walker_hazard|speed_reduced_by_obj_id|vehicle_affecting_id|walker_affecting_id)\b'),
    ('data_completeness_term', r'\b(?:incomplete|missing|limited|insufficient|available)\s+(?:actor|object|vehicle|simulation|sensor|metadata|data|record|list|information)(?:s|\b)|\b(?:actor|object|vehicle)\s+(?:list|records?)\b|\b(?:based on|according to|as indicated by)\s+(?:the\s+)?(?:provided|supplied|recorded|available|internal)\s+(?:data|information|evidence|notes|records?)\b'),
    ('urban_road_term', r'\b(?:lanes?|lane[- ](?:follow|change|keeping|position|markings?|lines?|divisions?|separation|boundaries)|lane_follow|change_lane(?:_left|_right)?|road markings?|road lines?|unmarked (?:[a-z-]+ ){0,4}roads?|roads? (?:is|are) unmarked|no (?:visible |clear )?markings?|center[- ]?lines?|centre[- ]?lines?|traffic[- ](?:lights?|signals?)|stop[- ]signs?|crosswalks?|zebra[- ]crossings?|pedestrian[- ]crossings?|sidewalks?|kerbs?|curbs?|roundabouts?|highways?|motorways?|freeways?|urban roads?)\b'),
    ('technical_distance_term', r'\b(?:origin[- ]?(?:range|distance)|reference[- ]point(?:s|[- ]distance)?|(?:closing|opening|stable)\s+range|range\s+(?:is\s+)?(?:closing|opening|rate|trend)|range[- ]rate|path candidates?|ttc|time[- ]to[- ]collision)\b'),
    ('vehicle_word_choice', r'\bcars?\b'),
)


def language_violations(label):
    violations=[]
    for key in FIELDS:
        for category, pattern in LANGUAGE_RULES:
            for match in re.finditer(pattern,label[key],flags=re.IGNORECASE):
                item={'field':key,'rule':category,'term':match.group(0)}
                if item not in violations: violations.append(item)
    return violations


class LanguageStyleError(ValueError):
    def __init__(self, violations):
        self.violations=violations
        super().__init__('Non-mine or internal wording: '+ '; '.join(f'{v["field"]}: {v["term"]}' for v in violations))


def correction_messages(messages, error, retry_number):
    # Keep original images and evidence, append a focused correction to the final user text.
    if isinstance(error, LanguageStyleError):
        fields=', '.join(sorted({v['field'] for v in error.violations}))
        terms=', '.join(sorted({v['term'] for v in error.violations},key=str.lower))
        correction=(f'Correction attempt {retry_number}: the previous draft failed the language-style check in {fields}. '
                    f'Do not reproduce these rejected expressions: {terms}. '
                    'Regenerate all four fields from the original physical facts. '
                    'Use haul truck or vehicle, intended haul-road path, driving space, '
                    'and increasing/decreasing distance. Do not discuss internal checks, '
                    'information sources or urban road infrastructure, including their absence. '
                    'State unresolved physical uncertainty directly. Keep the decision grounded; return only the JSON object.')
    else:
        correction=f'Correction attempt {retry_number}: return one complete JSON object with exactly the required keys and a JSON boolean for requires_review. No Markdown or additional commentary.'
    return messages[:-1]+[{'role':'user','content':messages[-1]['content']+[text_part(correction)]}]


def parse_label(raw):
    import re

    # Accept raw JSON or a single complete Markdown JSON code block.
    text = raw.strip()
    match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text,
                         flags=re.DOTALL | re.IGNORECASE)
    if match is not None:
        text = match.group(1).strip()

    label = json.loads(text)
    if not isinstance(label,dict) or set(label)!=set(FIELDS)|{'requires_review'}:
        raise ValueError('Incorrect JSON keys')
    for key in FIELDS:
        if not isinstance(label[key],str) or not label[key].strip():
            raise ValueError(f'Invalid text field: {key}')
    if type(label['requires_review']) is not bool:
        raise ValueError('requires_review must be a JSON boolean')
    violations=language_violations(label)
    if violations: raise LanguageStyleError(violations)
    return label




def discover_routes():
    """Strictly enumerate direct route children; never mix train and val."""
    for split in SPLITS:
        base = DATASET_ROOT / split
        if not base.is_dir():
            raise FileNotFoundError(f'Missing split: {base}')
        routes = sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith('.'))
        if not routes:
            raise RuntimeError(f'No route folders: {base}')
        if MAX_ROUTES_PER_SPLIT is not None:
            routes = routes[:MAX_ROUTES_PER_SPLIT]
        for route in routes:
            yield split, route


def index_frames(folder, suffix):
    if not folder.is_dir():
        raise FileNotFoundError(f'Missing required modality: {folder}')
    result = {}
    suffixes = (suffix,) if isinstance(suffix,str) else suffix
    for p in sorted(folder.iterdir()):
        ending = next((x for x in suffixes if p.name.lower().endswith(x)), None)
        if ending is None: continue
        stem = p.name[:-len(ending)]
        if p.is_file() and stem.isdigit():
            frame = int(stem)
            if frame in result:
                raise ValueError(f'Duplicate frame {frame}: {result[frame]} and {p}')
            result[frame] = p
    if not result:
        raise RuntimeError(f'No numbered {suffix} files in {folder}')
    return result


def select_complex(data):
    """Read only the final binary manifest. Invalid/missing data fails preflight."""
    manifest = load_json(data.route / COMPLEXITY_MANIFEST)
    if manifest.get('route') != data.rel or manifest.get('version') != EXPECTED_COMPLEXITY_VERSION:
        raise ValueError('Binary scene manifest route/version mismatch; run new 06 first')
    if not number(manifest.get('frame_dt_s')) or not math.isclose(manifest['frame_dt_s'], FRAME_DT):
        raise ValueError('Binary scene manifest frame interval mismatch; check 06 and 05')
    records = manifest.get('frames')
    if not isinstance(records, dict) or set(records) != {p.stem for p in data.rgb.values()}:
        raise ValueError('Binary scene manifest RGB list mismatch; rerun 06')
    selected, simple = [], 0
    synchronized = set(data.frames)
    for i,p in sorted(data.rgb.items()):
        r=records[p.stem]
        if type(r.get('frame_id')) is not int or r['frame_id']!=i or i not in synchronized:
            raise ValueError(f'Invalid binary record or missing modality: {p.stem}')
        flag,scene=r.get('needs_language'),r.get('scene_type')
        if flag is True and scene=='complex': selected.append(i)
        elif flag is False and scene=='simple': simple+=1
        else: raise ValueError(f'Invalid binary scene flag/type at {p.stem}')
    expected=dict(rgb=len(data.rgb),complex=len(selected),simple=simple)
    if manifest.get('counts')!=expected:
        raise ValueError('Binary scene manifest counts mismatch; rerun 06')
    return selected,simple


class RouteData:
    """04 context generation on demand, with a small bounded per-route cache."""
    def __init__(self, split, route):
        self.route = route
        self.rel = f'{split}/{route.name}'
        self.rgb = index_frames(route / 'rgb', ('.jpg', '.jpeg', '.png'))
        self.ms = index_frames(route / 'measurements', '.json.gz')
        self.bs = index_frames(route / 'boxes', '.json.gz')
        self.all_ids = set(self.rgb) | set(self.ms) | set(self.bs)
        self.frames = sorted(set(self.rgb) & set(self.ms) & set(self.bs))
        self.missing = {name: sorted(self.all_ids-set(index)) for name,index in
                        (('rgb', self.rgb), ('measurements', self.ms), ('boxes', self.bs))}
        ordered = sorted(self.all_ids)
        # Report contiguous index gaps without creating a potentially huge range/list.
        self.gaps = [[a+1,b-1] for a,b in zip(ordered,ordered[1:]) if b>a+1]
        if not self.frames:
            raise ValueError('No synchronized RGB/measurements/boxes frames')
        self.complex_frames, self.simple_count = select_complex(self)
        self.measurement = lru_cache(maxsize=32)(self._measurement)
        self.context = lru_cache(maxsize=32)(self._context)
        self.image = lru_cache(maxsize=32)(image_part)

    def _measurement(self, frame):
        m = read(self.ms[frame])
        if not isinstance(m,dict) or not number(m.get('speed')):
            raise ValueError(f'Invalid measurement speed or structure at frame {frame}')
        return m

    def _context(self, frame):
        m = self.measurement(frame)
        boxes = read(self.bs[frame])
        if not isinstance(boxes,list) or not all(isinstance(b,dict) for b in boxes):
            raise ValueError(f'Invalid boxes at frame {frame}')
        previous = self.measurement(frame-1) if frame-1 in self.ms else None
        evidence = make_context(m, boxes, previous)
        expert = {k:evidence.pop(k) for k in ('expert_hazard_indicators','expert_current_behavior')}
        return {'route':self.rel,'frame_id':frame,
                'current_annotation_evidence':evidence,'offline_expert_only':expert}

    def stem(self, frame):
        return self.rgb[frame].stem

    def messages(self, frame):
        context = self.context(frame)
        old = frame-HISTORY_LOOKBACK_FRAMES
        # Only past/current data; history is never shared between routes.
        previous = self.context(old) if old in self.ms and old in self.bs and old in self.rgb else None
        compact = compact_evidence(context, previous)
        ids = [j for j in range(frame-(HISTORY_IMAGES-1)*HISTORY_STRIDE,frame+1,HISTORY_STRIDE) if j in self.rgb]
        content = []
        for j in ids:
            content.extend([text_part(f'Front camera at t={(j-frame)*FRAME_DT:+.2f} s:'), self.image(self.rgb[j])])
        content.append(text_part(priority_evidence(compact)))
        content.append(text_part('Write the four fields as natural mine-driving language based on the physical facts, not the private notes. Return only JSON.'))
        return [{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':content}], deterministic_review_reasons(compact)

    def close(self):
        self.image.cache_clear()
        self.context.cache_clear()
        self.measurement.cache_clear()


def sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode('utf-8')).hexdigest()


def settings_fingerprint():
    # Keep provenance per label instead of writing annotation_config.json.
    # SPLITS, limits, overwrite and logging do not alter the model request.
    return sha(dict(pipeline=PIPELINE_VERSION,model=MODEL_NAME,temperature=TEMPERATURE,max_tokens=MAX_TOKENS,
                    prompt=SYSTEM_PROMPT,rules=LANGUAGE_RULES,haul_truck_type_ids=HAUL_TRUCK_TYPE_IDS,
                    max_attempts=MAX_ATTEMPTS,frame_dt=FRAME_DT,history_images=HISTORY_IMAGES,
                    history_stride=HISTORY_STRIDE,history_lookback=HISTORY_LOOKBACK_FRAMES,
                    object_radius=OBJECT_RADIUS,max_objects=MAX_OBJECTS,route_stride=ROUTE_SAMPLE_STRIDE,
                    max_other_actors=MAX_OTHER_ACTORS,near_radius=NEAR_RADIUS_M,path_margin=PATH_RADIUS_MARGIN_M,
                    range_deadband=RANGE_TREND_DEADBAND_MPS,speed_deadband=SPEED_SIMILAR_DEADBAND_MPS,
                    review_active_hazards=REVIEW_ACTIVE_HAZARDS,use_offline_expert=USE_OFFLINE_EXPERT))


def error_log(route, frame, stage, details):
    record = dict(time=datetime.now(timezone.utc).isoformat(), route=route, frame_id=frame, stage=stage, details=details)
    if ERROR_LOG is None:
        print(json.dumps(record,ensure_ascii=False),flush=True)
        return
    ERROR_LOG.parent.mkdir(parents=True,exist_ok=True)
    with ERROR_LOG.open('a',encoding='utf-8') as f:
        f.write(json.dumps(record,ensure_ascii=False,default=str)+'\n')


def is_api_error(exc):
    # Delayed import so dataset/prompt tests can run without an active server.
    from openai import APIError
    return isinstance(exc,APIError)


def generate(client, messages):
    errors=[]
    request=messages
    start=time.monotonic()
    for attempt in range(1,MAX_ATTEMPTS+1):
        raw=None
        try:
            r=client.chat.completions.create(model=MODEL_NAME,messages=request,
                temperature=TEMPERATURE,max_tokens=MAX_TOKENS)
            raw=r.choices[0].message.content or ''
            if r.choices[0].finish_reason!='stop':
                raise ValueError(f'Incomplete response: {r.choices[0].finish_reason}')
            label=parse_label(raw)
            return dict(label=label,accepted_request_sha256=sha(request),generation_attempt=attempt,
                        usage=r.usage.model_dump() if r.usage else None,elapsed_s=round(time.monotonic()-start,2)), errors, False
        except Exception as exc:
            api=is_api_error(exc)
            errors.append(dict(attempt=attempt,error=str(exc),api_error=api,raw_response=raw,
                               language_violations=exc.violations if isinstance(exc,LanguageStyleError) else []))
            # Invalid key/model/arguments are not fixed by regenerating text.
            if api and getattr(exc,'status_code',None) in (401,403,404,422):
                break
            if attempt<MAX_ATTEMPTS:
                request=correction_messages(messages,exc,attempt+1) if isinstance(exc,(ValueError,TypeError)) and not api else messages
                time.sleep(RETRY_DELAY_S)
    return None, errors, bool(errors and all(e['api_error'] for e in errors))


def process_frame(client, data, frame, config_sha):
    """One independent request. Never writes diagnostic intermediates to the route."""
    dest=data.route/'language_labels'/(data.stem(frame)+'.json')
    try:
        messages,reasons=data.messages(frame)
        digest=sha(messages)
        if not BENCHMARK_ONLY and dest.exists() and not OVERWRITE:
            saved=load_json(dest)
            if (saved.get('frame_id')!=frame or saved.get('route')!=data.rel or
                saved.get('request_sha256')!=digest or saved.get('settings_sha256')!=config_sha or
                saved.get('review_rule_reasons')!=reasons):
                raise ValueError('Existing label input/settings mismatch. Preserved; set OVERWRITE=True explicitly to regenerate.')
            label=parse_label(json.dumps(saved['label']))
            if reasons and not label['requires_review']:
                raise ValueError('Existing label has inconsistent review flag; set OVERWRITE=True to regenerate.')
            return dict(status='skipped',review=label['requires_review'])
    except Exception as exc:
        return dict(status='failed',stage='input_or_existing_label',details=str(exc),api_failure=False)
    result,errors,api_failure=generate(client,messages)
    if result is None:
        return dict(status='failed',stage='generation',details=errors,api_failure=api_failure)
    label=result['label']
    model_review=label['requires_review']
    if reasons:
        label['requires_review']=True
    if not BENCHMARK_ONLY:
        try:
            save_json(dest,dict(frame_id=frame,route=data.rel,request_sha256=digest,
                settings_sha256=config_sha,pipeline_version=PIPELINE_VERSION,
                model_requires_review=model_review,review_rule_reasons=reasons,**result))
        except Exception as exc:
            return dict(status='failed',stage='save',details=str(exc),api_failure=False)
    return dict(status='new',review=label['requires_review'],elapsed_s=result['elapsed_s'],
                attempts=result['generation_attempt'])


def process_route(client, data, config_sha, consecutive_api_failures, benchmark_remaining=None):
    counts={'new':0,'skipped':0,'failed':0,'review':0,'missing':0,'simple':data.simple_count,'complex':len(data.complex_frames),'attempted':0}
    frames=data.complex_frames
    if MAX_FRAMES_PER_ROUTE is not None:
        frames=frames[:MAX_FRAMES_PER_ROUTE]
    if BENCHMARK_ONLY:
        frames=frames[:min(BENCHMARK_PER_ROUTE, benchmark_remaining)]
    counts['attempted']=len(frames)
    missing=set().union(*map(set,data.missing.values()))
    counts['missing']=len(missing)+sum(b-a+1 for a,b in data.gaps)
    if counts['missing']:
        if not BENCHMARK_ONLY:
            error_log(data.rel,None,'frame_alignment',{'missing_by_modality':data.missing,'missing_index_ranges':data.gaps})
        print(f'  WARNING: {counts["missing"]} incomplete/missing frames',flush=True)
    print(f'  synchronized={len(data.frames)}, complex={len(data.complex_frames)}, simple={data.simple_count}, selected={len(frames)}, concurrency={CONCURRENT_REQUESTS}, '
          f'output={"BENCHMARK: no files written" if BENCHMARK_ONLY else data.route/"language_labels"}',flush=True)
    start=time.monotonic(); latencies=[]; retries=0; stopped=False
    iterator=iter(enumerate(frames,1))
    # Keep only CONCURRENT_REQUESTS tasks in flight. No unbounded list of image requests.
    with ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS) as pool:
        pending={}
        def submit_next():
            item=next(iterator,None)
            if item is None: return
            i,frame=item
            pending[pool.submit(process_frame,client,data,frame,config_sha)]=(i,frame)
        for _ in range(CONCURRENT_REQUESTS): submit_next()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                i,frame=pending.pop(future)
                prefix=f'  [{i}/{len(frames)}] {data.stem(frame)}'
                outcome=future.result()
                status=outcome['status']; counts[status]+=1
                if status=='failed':
                    if not BENCHMARK_ONLY:
                        error_log(data.rel,frame,outcome['stage'],outcome['details'])
                    details=outcome['details']
                    msg=details[-1]['error'] if isinstance(details,list) and details else str(details)
                    print(f'{prefix}: FAILED: {msg}',flush=True)
                    if outcome.get('api_failure'):
                        consecutive_api_failures+=1
                        if consecutive_api_failures>=MAX_CONSECUTIVE_API_FAILURES:
                            stopped=True
                    elif outcome['stage']=='generation':
                        consecutive_api_failures=0
                elif status=='skipped':
                    counts['review']+=int(outcome['review'])
                    print(f'{prefix}: SKIP (valid existing label)',flush=True)
                else:
                    consecutive_api_failures=0
                    counts['review']+=int(outcome['review'])
                    latencies.append(outcome['elapsed_s']); retries+=outcome['attempts']-1
                    elapsed=max(time.monotonic()-start,1e-9)
                    print(f'{prefix}: {"BENCH OK" if BENCHMARK_ONLY else "OK"}, review={outcome["review"]}, '
                          f'{outcome["elapsed_s"]:.2f}s, attempt={outcome["attempts"]}, '
                          f'route throughput={counts["new"]/elapsed:.3f} samples/s',flush=True)
            # After circuit breaker trips, finish already submitted requests, but submit no more.
            if not stopped:
                for _ in done: submit_next()
    elapsed=max(time.monotonic()-start,1e-9)
    rate=counts['new']/elapsed
    print(f'  PERFORMANCE: wall={elapsed:.2f}s, successful_new={counts["new"]}, '
          f'goodput={rate:.4f} samples/s ({rate*3600:.1f}/hour), retries_on_success={retries}',flush=True)
    if latencies:
        print(f'  mean_request_latency={sum(latencies)/len(latencies):.2f}s, '
              f'effective_wall_seconds_per_success={elapsed/len(latencies):.2f}s',flush=True)
    if stopped:
        raise RuntimeError('Repeated API failures. Stop batch; check Qwen service and rerun. Saved labels remain intact.')
    return counts,consecutive_api_failures


def main():
    from openai import OpenAI
    if (not SPLITS or len(set(SPLITS))!=len(SPLITS) or any(s not in ('train','val') for s in SPLITS)
        or not 1<=HISTORY_IMAGES<=4 or min(HISTORY_STRIDE,HISTORY_LOOKBACK_FRAMES,ROUTE_SAMPLE_STRIDE,MAX_ATTEMPTS,MAX_CONSECUTIVE_API_FAILURES,CONCURRENT_REQUESTS,BENCHMARK_FRAMES,BENCHMARK_PER_ROUTE)<1
        or not number(FRAME_DT) or FRAME_DT<=0
        or any(v is not None and (not isinstance(v,int) or v<1) for v in (MAX_ROUTES_PER_SPLIT,MAX_FRAMES_PER_ROUTE))):
        raise ValueError('Invalid configuration')
    routes=list(discover_routes())
    print(f'Dataset: {DATASET_ROOT} | routes={len(routes)} | splits={SPLITS} | concurrency={CONCURRENT_REQUESTS} | benchmark={BENCHMARK_ONLY}',flush=True)
    # Validate all manifests before spending GPU time, and calculate actual complex sample count.
    dataset_complex=0
    for split,route in routes:
        try:
            data=RouteData(split,route)
            try: dataset_complex+=len(data.complex_frames) if MAX_FRAMES_PER_ROUTE is None else min(len(data.complex_frames),MAX_FRAMES_PER_ROUTE)
            finally: data.close()
        except Exception as exc:
            raise RuntimeError(f'Preflight failed for {split}/{route.name}: {exc}') from exc
    print(f'Validated complex samples={dataset_complex:,}; estimated days at 0.204/s={dataset_complex/0.204/86400:.2f}',flush=True)
    if dataset_complex==0: raise RuntimeError('No complex samples; check new 06')
    client=OpenAI(base_url=API_BASE,api_key=API_KEY,timeout=TIMEOUT_S,max_retries=0)
    try:
        available={m.id for m in client.models.list().data}
        if MODEL_NAME not in available:
            raise RuntimeError(f'Model {MODEL_NAME!r} not exposed; available={sorted(available)}')
        config_sha=settings_fingerprint()
        total={'new':0,'skipped':0,'failed':0,'review':0,'missing':0,'simple':0,'complex':0,'attempted':0}
        failed_routes=0
        consecutive=0
        run_start=time.monotonic()
        if BENCHMARK_ONLY:
            # Alternate train and val, so both splits contribute when possible.
            from itertools import zip_longest
            groups = [[x for x in routes if x[0]==split] for split in SPLITS]
            routes = [x for row in zip_longest(*groups) for x in row if x is not None]
        for n,(split,route) in enumerate(routes,1):
            rel=f'{split}/{route.name}'
            print(f'\n[{n}/{len(routes)}] Route: {rel}',flush=True)
            try:
                data=RouteData(split,route)
            except Exception as exc:
                failed_routes+=1
                if not BENCHMARK_ONLY: error_log(rel,None,'route_input',str(exc))
                print(f'  FAILED route: {exc}',flush=True)
                continue
            try:
                counts,consecutive=process_route(client,data,config_sha,consecutive, BENCHMARK_FRAMES-total["attempted"] if BENCHMARK_ONLY else None)
            finally:
                data.close()
            for k,v in counts.items(): total[k]+=v
            print(f'  Route summary: {counts}',flush=True)
            elapsed=max(time.monotonic()-run_start,1e-9)
            rate=total['new']/elapsed
            print(f'  RUN: new={total["new"]}, skipped={total["skipped"]}, failed={total["failed"]}, wall={elapsed:.1f}s, goodput={rate:.4f} samples/s',flush=True)
            if BENCHMARK_ONLY and total["attempted"] >= BENCHMARK_FRAMES: break
        print(f'\nTOTAL: {total}; failed_routes={failed_routes}',flush=True)
        if BENCHMARK_ONLY:
            wall=max(time.monotonic()-run_start,1e-9)
            rate=total['new']/wall
            print(f'BENCHMARK FINAL: attempted={total["attempted"]}, success={total["new"]}, failed={total["failed"]}, wall={wall:.2f}s, goodput={rate:.4f} samples/s',flush=True)
            if rate>0:
                print(f'Projection: {dataset_complex/(rate*86400):.2f} days for {dataset_complex:,}; target={dataset_complex/(3*86400):.4f} samples/s',flush=True)
            if not total['attempted']:
                raise RuntimeError('No complex samples available for benchmark')
        if total['failed'] or total['missing'] or failed_routes:
            if not BENCHMARK_ONLY: print(f'Check failure log: {ERROR_LOG}',flush=True)
            raise SystemExit(1)
    finally:
        client.close()


if __name__=='__main__':
    main()
