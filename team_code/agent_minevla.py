"""MineVLA CARLA agent for the repository's local Bench2Drive evaluator.

Keeps the original SimLingo agent intact. Reuses its RoutePlanner/GNSS-UKF
initialization, longitudinal/lateral PID, and waypoint interpolation. The
observation/forward path is the trained MineVLA path, without Dreamer or
language-conditioned action sampling.

The original data collector uses simulator ego pose for elevation/pitch/roll.
For this local mining experiment, ego transform is supplied as localization.
Actor bounding boxes are logged after prediction, never provided to the model.
This is not a claim of official sensor-only Leaderboard compliance.
"""
import os
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace

# ======================= 本地配置（无新增命令行参数） =======================
# Existing evaluator --agent-config can override CHECKPOINT_PATH with an explicit
# .ckpt path. The evaluator appends +route_name; that suffix is for recording only.
CHECKPOINT_PATH = '/media/kemove/8T/ll/2/outputs/2026_12_28_18_15_07_minevla_seed_9876/checkpoints/epoch-08.ckpt'
TRAIN_CONFIG_PATH = None  # None -> checkpoint.parent.parent/.hydra/config.yaml
OUTPUT_ROOT = '/media/kemove/8T/ll/2/outputs/minevla_closed_loop'
DEVICE = 'cuda:0'         # relative to CUDA_VISIBLE_DEVICES in existing eval launcher

SIM_FPS = 20
LANGUAGE_GENERATION_HZ = 1
SAVE_SENSOR_HZ = 4
GENERATE_LANGUAGE = True
SAVE_LANGUAGE = True
SAVE_RGB = True
SAVE_TOPDOWN_RGB = True  # extra recording-only RGB camera, not a model input
SAVE_BEV_NPZ = True
SAVE_BEV_PNG = True
SAVE_PREDICTIONS = True
SAVE_MEASUREMENTS = True  # ego_matrix, raw/normalized ego state, navigation, control
SAVE_BOUNDING_BOXES = True
SAVE_INFERENCE_TIME = True
SAVE_ACTUAL_TRAJECTORY = True
SAVE_RAW_LIDAR = False
# Combined visualization is intentionally not generated; render from saved data offline.
SAVE_VISUALIZATION = False
BOX_RADIUS_M = 100.
PRINT_EVERY = 100
# Mining collection extrinsics from team_code/config.py at commit 556714b.
# Override only MineVLA's config; leave the original SimLingo agent unchanged.
CAMERA_POS = [6.,0.,6.9]
CAMERA_ROT = [0.,0.,0.]  # roll, pitch, yaw (deg)
CAMERA_WIDTH = 1024
CAMERA_HEIGHT = 512
CAMERA_FOV = 110
# Rigid ego-relative RGB camera for qualitative results only. At z=40 m
# and 90 deg FOV the footprint on ego z=0 is approximately 80 x 80 m.
TOPDOWN_POS = [10., 0., 40.]
TOPDOWN_ROT = [0., -90., 0.]  # roll, pitch, yaw: straight down; ego forward is image up
TOPDOWN_WIDTH = 1024
TOPDOWN_HEIGHT = 1024
TOPDOWN_FOV = 90
TOPDOWN_SENSOR_ID = "rgb_topdown"
LIDAR_POS = [6.,0.,6.9]
LIDAR_ROT = [0.,0.,-90.]  # roll, pitch, yaw (deg)
LIDAR_ROTATION_HZ = 10
LIDAR_POINTS_PER_SECOND = 600000
# ============================================================================

ROOT=Path(__file__).resolve().parents[1]
for p in (str(ROOT),str(ROOT/'team_code')):
    if p not in sys.path: sys.path.insert(0,p)

import carla
import cv2
import numpy as np
import torch
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF
from leaderboard.autoagents import autonomous_agent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from team_code.agent_simlingo import (LingoAgent, bicycle_model_forward,
    measurement_function_hx, state_mean, measurement_mean, residual_state_x,
    residual_measurement_h)
from team_code.config_simlingo import GlobalConfig
from team_code.minevla_environment import (EGO_BLUEPRINT, BACKGROUND_BLUEPRINTS,
    COLLECTION_REVISION, MIN_SPEED_CHECKPOINTS, BLOCKED_TIMEOUT_S)
from team_code.nav_planner import LateralPIDController
import team_code.transfuser_utils as t_u
from team_code.minevla_inference import (InferenceRuntime, RunRecorder, rasterize,
    align_half_sweeps, parse_language, BEV_CONFIG)


def get_entry_point():
    return 'MineVLAAgent'


def vector(v):
    return [float(v.x),float(v.y),float(v.z)]


def command_value(c):
    v=int(c.value if hasattr(c,'value') else c)
    if v not in (1,2,3,4,5,6):
        raise ValueError('Navigation command outside training vocabulary: {}'.format(v))
    return v


def interval(hz):
    if hz<=0 or not np.isclose(SIM_FPS/hz,round(SIM_FPS/hz)):
        raise ValueError('Recording and language rates must divide the simulator FPS')
    return int(round(SIM_FPS/hz))


def select_checkpoint(path_to_conf_file,route_index=None):
    # The current evaluator appends '+'+save_name to args.agent_config. It can
    # append more than once across routes; first field is always the checkpoint.
    pieces=str(path_to_conf_file or '').split('+')
    candidate=pieces[0]
    checkpoint=Path(candidate or CHECKPOINT_PATH).expanduser()
    if checkpoint.suffix!='.ckpt':
        raise ValueError('Agent config must be a MineVLA Lightning .ckpt path (not best_encoder.pt)')
    name=route_index or (pieces[-1] if len(pieces)>1 else Path(os.environ.get('ROUTES','route')).stem)
    # Evaluator-provided name is a folder label, not a file path.
    name=str(name).replace('/','_').replace('\\','_') or 'route'
    if name in ('.','..'): name='route'
    return checkpoint,name


def boxes_for_logging(hero,matrix,radius):
    """Simulator actor annotations, strictly offline only (not traversability labels)."""
    inv=np.linalg.inv(matrix)
    objects=[]
    for actor in hero.get_world().get_actors():
        if actor.id==hero.id or not actor.is_alive:
            continue
        kind=actor.type_id
        if not kind.startswith(('vehicle.','walker.','static.','traffic.')):
            continue
        try:
            tr=actor.get_transform(); bbox=actor.bounding_box
            world=np.asarray(tr.get_matrix(),dtype=np.float64)
            center=inv @ world @ np.array([bbox.location.x,bbox.location.y,bbox.location.z,1.])
            if np.linalg.norm(center[:2])>radius: continue
            verts=np.array([vector(v)+[1.] for v in bbox.get_world_vertices(tr)],dtype=np.float64)
            local=(inv @ verts.T).T[:,:3]
            vel=np.asarray(vector(actor.get_velocity()),dtype=np.float64)
            objects.append(dict(id=int(actor.id),type_id=kind,center_ego_xyz_m=center[:3].tolist(),
                extent_half_xyz_m=vector(bbox.extent),corners_ego_xyz_m=local.tolist(),
                actor_world_matrix=world.tolist(),actor_yaw_world_deg=float(tr.rotation.yaw),
                velocity_world_mps=vel.tolist(),speed_mps=float(np.linalg.norm(vel))))
        except (RuntimeError,AttributeError):
            # Actors may disappear between enumeration and reading. Missing boxes
            # do not cause a model/controller failure or substitute fabricated data.
            continue
    return dict(source='CARLA actor ground truth; offline only; not model input',
                radius_m=radius,objects=objects)


class MineVLAAgent(LingoAgent):
    """The original controller with a MineVLA observation-only neural policy."""
    def setup(self,path_to_conf_file,route_index=None):
        # Do not call legacy setup: it expects a different checkpoint and model,
        # creates legacy prompts, and enables per-tick language generation.
        self.track=autonomous_agent.Track.SENSORS  # local evaluator API, see module docstring
        self.step=-1; self.initialized=False
        self.config=GlobalConfig()
        self.config.camera_pos_0=list(CAMERA_POS)
        self.config.camera_rot_0=list(CAMERA_ROT)
        self.config.camera_width_0=CAMERA_WIDTH
        self.config.camera_height_0=CAMERA_HEIGHT
        self.config.camera_fov_0=CAMERA_FOV
        self.carla_frame_rate=1./SIM_FPS
        self.config.carla_frame_rate=self.carla_frame_rate
        self.config.carla_fps=SIM_FPS
        self.config.data_save_freq=5  # original 0.25 s speed waypoint interval
        self.config.wp_dilation=1
        if SAVE_VISUALIZATION:
            raise ValueError('Online composite visualization is disabled; use saved source data offline')
        self.sensor_interval=interval(SAVE_SENSOR_HZ)
        self.language_interval=interval(LANGUAGE_GENERATION_HZ)
        if self.language_interval%self.sensor_interval:
            raise ValueError('Every generated language frame must have synchronized saved sensors')
        if SIM_FPS!=20 or LIDAR_ROTATION_HZ!=10:
            raise ValueError('Two consecutive half-sweeps require the original 20 Hz/10 Hz rates')
        self.device=torch.device(DEVICE)
        # Existing local wrapper uses SAVE_PATH at import time to permit mining
        # sensor mounts over 3 m. Fail early rather than silently moving LiDAR.
        from leaderboard.autoagents.agent_wrapper import MAX_ALLOWED_RADIUS_SENSOR
        mounts = [CAMERA_POS, LIDAR_POS] + ([TOPDOWN_POS] if SAVE_TOPDOWN_RGB else [])
        if max(np.linalg.norm(p) for p in mounts)>MAX_ALLOWED_RADIUS_SENSOR:
            raise RuntimeError('The local evaluator must be started with SAVE_PATH set before import to allow the mining sensor mounts (including top-down RGB); no sensor validation code is patched.')
        # Setup occurs after the route's hero is spawned. Reject the old urban
        # environment before loading the expensive model checkpoint.
        hero,_,_=self._ego()
        print('[MineVLA] ego={} RGB pose={} LiDAR pose={}'.format(
            hero.type_id,CAMERA_POS,LIDAR_POS),flush=True)
        self.control=carla.VehicleControl(steer=0.,throttle=0.,brake=1.)
        self.speed_controller=t_u.PIDController(k_p=self.config.speed_kp,k_i=self.config.speed_ki,
                                               k_d=self.config.speed_kd,n=self.config.speed_n)
        self.turn_controller=LateralPIDController(inference_mode=False)
        self.stuck_detector=0; self.force_move=0
        self.commands=deque((4,4),maxlen=2); self.next_commands=deque((4,4),maxlen=2)
        self.target_point_prev=np.full(3,1e5)
        self.route_planner_min_distance=7.5
        self.route_planner_max_distance=50.
        self.points=MerweScaledSigmaPoints(n=4,alpha=.00001,beta=2,kappa=0,subtract=residual_state_x)
        self.ukf=UKF(dim_x=4,dim_z=4,fx=bicycle_model_forward,hx=measurement_function_hx,
                    dt=self.carla_frame_rate,points=self.points,x_mean_fn=state_mean,
                    z_mean_fn=measurement_mean,residual_x=residual_state_x,
                    residual_z=residual_measurement_h)
        self.ukf.P=np.diag([.5,.5,.000001,.000001])
        self.ukf.R=np.diag([.5,.5,.000000000000001,.000000000000001])
        self.ukf.Q=np.diag([.0001,.0001,.001,.001]); self.filter_initialized=False
        self.last_half=None; self.last_frame=None; self.last_matrix=None; self.last_yaw=None
        self.lidar_config=SimpleNamespace(lidar_pos=LIDAR_POS,lidar_rot=LIDAR_ROT)
        # The wrapper checks radius at import time; the repository's existing local
        # collection/evaluation convention sets SAVE_PATH before starting evaluator.
        # Do not patch official sensor validation.
        checkpoint,route_name=select_checkpoint(path_to_conf_file,route_index)
        torch.set_float32_matmul_precision('high')
        self.runtime=InferenceRuntime(checkpoint,TRAIN_CONFIG_PATH,DEVICE,profile=SAVE_INFERENCE_TIME)
        self.model=self.runtime.model
        self.bev_enabled=bool(self.model.bev_enabled)
        print('[MineVLA] mine_bev_enabled={} lidar_sensor_enabled={}'.format(
            self.bev_enabled,self.bev_enabled),flush=True)
        save_root=Path(os.environ.get('SAVE_PATH') or OUTPUT_ROOT).expanduser().resolve()
        run_root=save_root/route_name
        if run_root.exists():
            run_root=save_root/(route_name+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        self.save_path=run_root
        options={k:bool(globals()[k]) for k in ('SAVE_RGB','SAVE_TOPDOWN_RGB','SAVE_BEV_NPZ','SAVE_BEV_PNG',
            'SAVE_PREDICTIONS','SAVE_LANGUAGE','SAVE_MEASUREMENTS','SAVE_BOUNDING_BOXES',
            'SAVE_RAW_LIDAR','SAVE_INFERENCE_TIME','SAVE_ACTUAL_TRAJECTORY','SAVE_VISUALIZATION')}
        # No-BEV: no LiDAR sensor, point cloud, rasterization, or LiDAR outputs.
        if not self.bev_enabled:
            for key in ('SAVE_BEV_NPZ','SAVE_BEV_PNG','SAVE_RAW_LIDAR'):
                options[key]=False
        meta=dict(checkpoint=str(self.runtime.checkpoint_path),training_config=str(self.runtime.config_path),
            checkpoint_epoch=self.runtime.epoch,checkpoint_global_step=self.runtime.global_step,
            route_name=route_name,route_xml=os.environ.get('ROUTES'),sim_fps=SIM_FPS,
            action_inference_hz_simulation=SIM_FPS,language_generation_hz_simulation=LANGUAGE_GENERATION_HZ,
            generate_language=GENERATE_LANGUAGE,sensor_save_hz_simulation=SAVE_SENSOR_HZ,
            language_max_new_tokens=self.model.max_language_tokens,language_controls_action=False,
            scene_encoder_enabled=self.model.scene_enabled,mine_bev_enabled=self.model.bev_enabled,
            visual_tokens=512,scene_state_source='CARLA ego transform + speedometer + navigation; local simulated localization',
            actor_annotations_model_input=False,
            lidar_sensor_enabled=self.bev_enabled,
            bev_config=BEV_CONFIG if self.bev_enabled else None,
            ego_blueprint=hero.type_id,background_blueprints=list(BACKGROUND_BLUEPRINTS),
            mining_collection_revision=COLLECTION_REVISION,
            traffic_manager_seed=os.environ.get('MINEVLA_TRAFFIC_SEED'),
            minimum_speed_checkpoints=MIN_SPEED_CHECKPOINTS,blocked_timeout_s=BLOCKED_TIMEOUT_S,
            lidar_pose_xyz_m=LIDAR_POS if self.bev_enabled else None,
            lidar_rotation_deg=LIDAR_ROT if self.bev_enabled else None,
            lidar_rotation_hz=LIDAR_ROTATION_HZ if self.bev_enabled else None,
            lidar_points_per_second=LIDAR_POINTS_PER_SECOND if self.bev_enabled else None,
            camera_pose_xyz_m=self.config.camera_pos_0,camera_rotation_deg=self.config.camera_rot_0,
            camera_size_wh=[self.config.camera_width_0,self.config.camera_height_0],camera_fov_deg=self.config.camera_fov_0,
            topdown_camera_enabled=SAVE_TOPDOWN_RGB,
            topdown_camera_sensor_id=TOPDOWN_SENSOR_ID,
            topdown_camera_pose_xyz_m=TOPDOWN_POS,topdown_camera_rotation_deg=TOPDOWN_ROT,
            topdown_camera_size_wh=[TOPDOWN_WIDTH,TOPDOWN_HEIGHT],topdown_camera_fov_deg=TOPDOWN_FOV,
            topdown_camera_attachment="rigid, ego relative",topdown_camera_model_input=False,
            topdown_camera_save_hz_simulation=SAVE_SENSOR_HZ,
            initial_brake_frames=int(self.config.inital_frames_delay),
            prediction_coordinate_system='CARLA ego x forward y right, metres',
            speed_waypoint_times_s=[.25*i for i in range(1,11)],path_reference_distances_m=list(range(20)),
            timing_note='Module CUDA-event timing, synchronized model wall time. Sim FPS is not wall-clock throughput.',
            save_options=options)
        self.recorder=RunRecorder(run_root,options,meta)
        print('[MineVLA] outputs: {}'.format(run_root),flush=True)

    def sensors(self):
        # Camera and LiDAR use the mining collection mounts. Original IMU,
        # GNSS and speedometer remain unchanged. AgentWrapper sets raycast attributes (85 m,
        # 64 channels, 10 Hz, 600k points/s) in the repository's local evaluator.
        sensors=super().sensors()
        if self.bev_enabled:
            sensors.append(dict(type='sensor.lidar.ray_cast',id='lidar',
                x=LIDAR_POS[0],y=LIDAR_POS[1],z=LIDAR_POS[2],roll=LIDAR_ROT[0],
                pitch=LIDAR_ROT[1],yaw=LIDAR_ROT[2],rotation_frequency=LIDAR_ROTATION_HZ,
                points_per_second=LIDAR_POINTS_PER_SECOND))
        if SAVE_TOPDOWN_RGB:
            sensors.append(dict(type='sensor.camera.rgb',id=TOPDOWN_SENSOR_ID,
                x=TOPDOWN_POS[0],y=TOPDOWN_POS[1],z=TOPDOWN_POS[2],
                roll=TOPDOWN_ROT[0],pitch=TOPDOWN_ROT[1],yaw=TOPDOWN_ROT[2],
                width=TOPDOWN_WIDTH,height=TOPDOWN_HEIGHT,fov=TOPDOWN_FOV))
        return sensors

    def _ego(self):
        hero=getattr(self,'hero_actor',None)
        if hero is None or not hero.is_alive:
            hero=CarlaDataProvider.get_hero_actor()
        if hero is None or not hero.is_alive:
            raise RuntimeError('No CARLA hero vehicle for ego localization')
        if hero.type_id!=EGO_BLUEPRINT:
            raise RuntimeError('MineVLA requires mining ego {}, got {}. Use the mining evaluator.'.format(
                EGO_BLUEPRINT,hero.type_id))
        self.hero_actor=hero
        tr=hero.get_transform()
        matrix=np.asarray(tr.get_matrix(),dtype=np.float64)
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all():
            raise ValueError('Invalid CARLA ego localization matrix')
        return hero,tr,matrix

    def _navigation(self,input_data,matrix):
        # Reproduce original agent's GNSS conversion and UKF filtering, and the
        # original collector's delayed current AND next command buffers.
        gps=self._route_planner.convert_gps_to_carla(input_data['gps'][1])
        compass=float(t_u.preprocess_compass(input_data['imu'][1][-1]))
        speed=float(input_data['speed'][1]['speed'])
        obs=np.array([gps[0],gps[1],t_u.normalize_angle(compass),speed])
        if not np.isfinite(obs).all(): raise ValueError('Invalid navigation sensor reading')
        if not self.filter_initialized:
            self.ukf.x=obs.copy(); self.filter_initialized=True
        self.ukf.predict(steer=self.control.steer,throttle=self.control.throttle,brake=self.control.brake)
        self.ukf.update(obs)
        pos=self.ukf.x[:2].copy()
        remaining=self._route_planner.run_step(np.append(pos,gps[2]))
        if not remaining: raise RuntimeError('Empty navigation route')
        i=min(1,len(remaining)-1); j=min(2,len(remaining)-1)
        target,c=remaining[i]; nxt,nc=remaining[j]
        c,nc=command_value(c),command_value(nc)
        target=np.asarray(target,dtype=np.float64); nxt=np.asarray(nxt,dtype=np.float64)
        # Keep the collector's exact trigger and command indexing.
        if (target!=self.target_point_prev).all():
            self.target_point_prev=target.copy(); self.commands.append(c); self.next_commands.append(nc)
        local=lambda p: np.asarray(t_u.inverse_conversion_2d(p[:2],pos,compass),dtype=np.float64).tolist()
        return dict(speed=speed,command=int(self.commands[-2]),next_command=int(self.next_commands[-2]),
            target_point=local(target),target_point_next=local(nxt),target_point_world=target.tolist(),
            target_point_next_world=nxt.tolist(),far_command=c,next_far_command=nc,
            pos_global=np.append(pos,gps[2]).tolist(),theta=compass,
            pos_global_filtered=pos.tolist(),compass_rad=compass,gps_raw=np.asarray(input_data['gps'][1]).tolist(),
            navigation_route_ego_xy=[local(p) for p,_ in list(remaining)[:100]],
            navigation_route_world_xyz=[np.asarray(p).tolist() for p,_ in list(remaining)[:100]],
            ego_matrix=matrix.tolist())

    def _point_cloud(self,input_data,matrix,yaw,frame):
        lidar_frame=int(input_data['lidar'][0])
        if lidar_frame!=frame:
            raise RuntimeError('RGB/LiDAR frame mismatch: {} / {}'.format(frame,lidar_frame))
        current=t_u.lidar_to_ego_coordinate(self.lidar_config,input_data['lidar'])
        cloud=None
        if self.last_half is not None and self.last_frame==frame-1:
            cloud=align_half_sweeps(current,self.last_half,matrix,self.last_matrix,yaw,self.last_yaw)
        self.last_half=current.copy(); self.last_frame=frame
        self.last_matrix=matrix.copy(); self.last_yaw=yaw
        return cloud

    def _desired_speed(self,waypoints):
        # Exact original control_pid definition, not the mean future speed.
        one_second=int(self.config.carla_fps//(self.config.wp_dilation*self.config.data_save_freq))
        half_second=one_second//2
        return float(np.linalg.norm(waypoints[half_second-2]-waypoints[one_second-2])*2.)

    @torch.inference_mode()
    def run_step(self,input_data,timestamp,sensors=None):
        self.step+=1
        if not self.initialized:
            # Reuse original _init to configure GNSS map reference and RoutePlanner.
            self._init()
        hero,tr,matrix=self._ego()
        if self.step==0:
            dt=hero.get_world().get_settings().fixed_delta_seconds
            if dt is None or not np.isclose(dt,1./SIM_FPS,atol=1e-6):
                raise ValueError('Expected synchronous simulator at 20 Hz, got dt={!r}'.format(dt))
        frame=int(input_data['rgb_0'][0]); now=float(timestamp)
        t0=time.perf_counter()
        measurement=self._navigation(input_data,matrix)
        angles=dict(roll=float(tr.rotation.roll),pitch=float(tr.rotation.pitch),yaw=float(tr.rotation.yaw))
        measurement.update(rotation_deg=angles,elevation_m=float(matrix[2,3]),
            imu_raw=np.asarray(input_data['imu'][1],dtype=float).tolist(),
            acceleration_world_mps2=vector(hero.get_acceleration()),angular_velocity_world_deg_s=vector(hero.get_angular_velocity()))
        # CARLA IMU compass may be NaN. Keep the raw observation auditable without
        # writing nonstandard JSON NaN; model uses the original preprocess_compass.
        measurement['imu_raw']=[float(x) if np.isfinite(x) else None for x in measurement['imu_raw']]
        t_bev=time.perf_counter()
        cloud=None
        if self.bev_enabled:
            cloud=self._point_cloud(input_data,matrix,angles['yaw'],frame)
            observation_ready=cloud is not None
        else:
            # Match the full model's initial one-frame delay and frame-gap rule,
            # using only front RGB frame IDs (no LiDAR dependency). The original
            # initial brake period and PID update schedule remain unchanged.
            observation_ready=self.last_frame is not None and self.last_frame==frame-1
            self.last_frame=frame
        common=dict(frame_id=frame,step=self.step,sim_time_s=now)
        prediction=language=timings=jpeg=bev=None
        control=carla.VehicleControl(steer=0.,throttle=0.,brake=1.)
        desired_speed=None; force=False
        save_sensor=False
        if observation_ready:
            if self.bev_enabled:
                bev=rasterize(cloud)
                bev_ms=(time.perf_counter()-t_bev)*1000.
            else:
                bev_ms=None  # absent modality, not a zero-valued dummy input
            batch,prompt,state,jpeg,prep_ms=self.runtime.prepare_batch(input_data['rgb_0'][1],bev,measurement)
            measurement['ego_state_normalized']=state.tolist()
            want_language=bool(GENERATE_LANGUAGE and self.step%self.language_interval==0)
            path,waypoints,text,n_tokens,eos,timings=self.runtime.infer(batch,want_language)
            timings.update(bev_preprocess_ms=bev_ms,image_state_prompt_ms=prep_ms,
                total_inference_ms=(time.perf_counter()-t0)*1000.,generated_language=want_language)
            prediction=dict(path=path.tolist(),speed_waypoints=waypoints.tolist(),
                coordinate_system='ego x forward, y right, metres',
                speed_waypoint_times_s=[.25*i for i in range(1,11)])
            if text is not None:
                fields,valid=parse_language(text)
                language=dict(prompt=prompt,answer=text,parsed_fields=fields,json_valid=valid,
                    generated_token_count=n_tokens,eos_reached=eos,language_controls_action=False)
            desired_speed=self._desired_speed(waypoints)
            # The exact original longitudinal/lateral controller operates on CPU
            # tensors after decoding. No generated language is used as an input.
            steer,throttle,brake=self.control_pid(torch.from_numpy(path[None]),
                torch.tensor([round(measurement['speed'],1)],dtype=torch.float32),torch.from_numpy(waypoints[None]))
            if round(measurement['speed'],1)<.1: self.stuck_detector+=1
            else: self.stuck_detector=0
            if self.stuck_detector>self.config.stuck_threshold: self.force_move=self.config.creep_duration
            if self.force_move>0:
                throttle=max(self.config.creep_throttle,throttle); brake=False
                self.force_move-=1; force=True
            control=carla.VehicleControl(steer=float(steer),throttle=float(throttle),brake=float(brake))
            save_sensor=self.step%self.sensor_interval==0
            timings['sensor_saved']=save_sensor
        else:
            # Wait for consecutive observations at startup or after a frame gap.
            # Log pose/control even when no inference is performed.
            measurement['ego_state_normalized']=None
        # Original configuration calls for a startup brake interval; send and log
        # the SAME control to CARLA and the UKF (old agent returned a different one).
        warmup=self.step<int(self.config.inital_frames_delay)
        if warmup:
            control=carla.VehicleControl(steer=0.,throttle=0.,brake=1.)
        self.control=control
        control_record=dict(steer=float(control.steer),throttle=float(control.throttle),brake=float(control.brake),
            desired_speed_mps=desired_speed,controller_speed_mps=round(measurement['speed'],1),
            force_move=bool(force and not warmup),warmup_brake=warmup,
            full_lidar_available=cloud is not None,observation_ready=observation_ready,
            stuck_detector=int(self.stuck_detector))
        boxes=dict(source='CARLA actor ground truth; offline only',objects=[])
        if save_sensor and SAVE_BOUNDING_BOXES:
            try: boxes=boxes_for_logging(hero,matrix,BOX_RADIUS_M)
            except Exception as e:
                print('[MineVLA] offline box logging error: {}'.format(e),flush=True)
                boxes['error']=str(e)
        # Only here do actor annotations enter the data path, AFTER the model and PID.
        # The extra camera is read only after inference and control, on the
        # same saved sensor frames. Never use it in prepare_batch or PID.
        topdown_jpeg=None
        if save_sensor and SAVE_TOPDOWN_RGB:
            topdown_frame, topdown_image = input_data[TOPDOWN_SENSOR_ID]
            if int(topdown_frame)!=frame:
                raise RuntimeError('Front/top-down RGB frame mismatch: {} / {}'.format(frame,topdown_frame))
            if (topdown_image.ndim!=3 or topdown_image.shape[:2]!=(TOPDOWN_HEIGHT,TOPDOWN_WIDTH)
                    or topdown_image.shape[2]<3 or topdown_image.dtype!=np.uint8):
                raise ValueError('Unexpected top-down RGB sensor image shape/dtype: {} {}'.format(
                    topdown_image.shape,topdown_image.dtype))
            ok, encoded=cv2.imencode('.jpg',np.ascontiguousarray(topdown_image[:,:,:3]),
                                     [cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok:
                raise RuntimeError('Top-down RGB JPEG encoding failed')
            topdown_jpeg=encoded.tobytes()
        self.recorder.save(common,measurement,control_record,prediction,language,timings,jpeg,bev,boxes,cloud,save_sensor,
                           topdown_jpeg=topdown_jpeg)
        if self.step%PRINT_EVERY==0:
            print('[MineVLA] step={} frame={} speed={:.2f} desired={} language={} saved={}'.format(
                self.step,frame,measurement['speed'],desired_speed,language is not None,save_sensor),flush=True)
        return control

    def destroy(self,results=None):
        # The evaluator owns official route scores. Flush our qualitative artifacts
        # without touching its checkpoint/results file or the trained model weights.
        if hasattr(self,'recorder'):
            self.recorder.close()
        if hasattr(self,'model'): del self.model
        if hasattr(self,'runtime'): del self.runtime
        if torch.cuda.is_available(): torch.cuda.empty_cache()
