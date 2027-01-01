"""MineVLA closed-loop neural inference and logging utilities.

The trained model, state builder, prompt, tokenizer and visual preprocessing are
reused from simlingo_training. No network weights or training code are changed.
"""
import csv
import hashlib
import inspect
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from simlingo_training.dataloader.dataset_mine import MineDataModule, prompt_text
from simlingo_training.models.minevla import MineVLAModel
from simlingo_training.utils.internvl2_utils import preprocess_image_batch
from simlingo_training.utils.minevla_io import BEV_CONTRACT, LANGUAGE_FIELDS, load_scene_checkpoint, scene_state


# Same three-channel definition and arithmetic as generate_lidar_bev.rasterize.
# The recorded LAZ has 0.01 m precision; live XYZ is not LAZ encoded.
BEV_CONFIG = dict(BEV_CONTRACT, save_raw_layers=False,
    coordinate_system='CARLA ego frame: x forward, y right, z up; no additional extrinsic transform',
    layout='CHW; row 0 forward, col 0 left; XY half-open, Z inclusive; empty cell all zero')


def rasterize(xyz, cfg=BEV_CONFIG):
    """Exactly the offline geometry rasterizer, with the same fixed config."""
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
    return np.stack((height(max_z), height(min_z), density)).reshape(3,h,w).astype(np.float32)


def align_half_sweeps(current, previous, current_matrix, previous_matrix, current_yaw, previous_yaw):
    """Same yaw-only motion compensation as team_code/data_agent.py:257-283.

    Both inputs have already been transformed from LiDAR to ego coordinates.
    Yaw in degrees; translation in global metres. Do not silently substitute a
    full SE(3) deskew, which differs from the collector on sloped roads.
    """
    yaw = np.deg2rad(current_yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    r = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    translation = r.T @ (current_matrix[:3,3]-previous_matrix[:3,3])
    relative_yaw = np.deg2rad((current_yaw-previous_yaw+180.)%360.-180.)
    c, s = np.cos(relative_yaw), np.sin(relative_yaw)
    rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    aligned = (rot.T @ (previous-translation).T).T
    return np.concatenate((current,aligned),axis=0)


def image_input(camera_bgr):
    """Match collection's OpenCV JPEG, training crop and InternVL two tiles."""
    camera_bgr = np.ascontiguousarray(camera_bgr[:,:,:3])
    ok, encoded = cv2.imencode('.jpg', camera_bgr)
    if not ok:
        raise ValueError('Front camera JPEG encoding failed')
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError('Front camera JPEG decoding failed')
    rgb = cv2.cvtColor(decoded,cv2.COLOR_BGR2RGB)
    h = rgb.shape[0]
    chw = np.ascontiguousarray(rgb[:int(h-(h*4.8)//16)].transpose(2,0,1))
    pixels = preprocess_image_batch([torch.from_numpy(chw)],input_size=448,
                    use_global_img=False,max_num_grid=2)['pixel_values']
    if tuple(pixels.shape) != (1,2,3,448,448):
        raise ValueError('Expected camera tiles [1,2,3,448,448], got {}'.format(tuple(pixels.shape)))
    return pixels, encoded.tobytes()


def parse_language(text):
    """Never replace model output with repaired/invented text. JSON parse is optional."""
    try:
        doc=json.loads(text)
    except (ValueError,TypeError):
        return None,False
    valid = isinstance(doc,dict) and set(doc)==set(LANGUAGE_FIELDS) and all(
        isinstance(doc.get(k),str) and bool(doc[k].strip()) for k in LANGUAGE_FIELDS)
    return ({k:doc[k] for k in LANGUAGE_FIELDS} if valid else None),valid


def read_checkpoint(path):
    kwargs={'map_location':'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only']=False  # trusted locally trained Lightning checkpoint
    return torch.load(str(path),**kwargs)


class InferenceRuntime:
    """Restore exact MineVLAModel, prepare observation-only batches, profile inference."""
    def __init__(self, checkpoint_path, config_path=None, device='cuda:0', profile=True):
        self.checkpoint_path=Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        self.config_path=(Path(config_path).expanduser().resolve() if config_path else
                          self.checkpoint_path.parent.parent/'.hydra'/'config.yaml')
        self.cfg=OmegaConf.load(str(self.config_path))
        cfg=OmegaConf.to_container(self.cfg,resolve=True,throw_on_missing=True)
        model_cfg=dict(cfg['model']); data_cfg=dict(cfg['data_module'])
        if model_cfg.pop('_target_')!='simlingo_training.models.minevla.MineVLAModel':
            raise ValueError('Expected MineVLA training config, not legacy SimLingo')
        if data_cfg.pop('_target_')!='simlingo_training.dataloader.dataset_mine.MineDataModule':
            raise ValueError('Expected MineDataModule training config')
        self.device=torch.device(device)
        if self.device.type!='cuda' or not torch.cuda.is_available():
            raise RuntimeError('MineVLA closed-loop evaluation requires CUDA')
        torch.cuda.set_device(self.device)
        self.profile=bool(profile)
        self.bf16=cfg.get('precision')=='bf16-mixed'
        variant=model_cfg['vision_model']['variant']
        processor=AutoTokenizer.from_pretrained(variant,trust_remote_code=True,local_files_only=True)
        # Constructor only; no setup(), dataset read, or offline language/trajectory labels.
        dm=MineDataModule(processor=processor,encoder_variant=variant,
                          llm_variant=model_cfg['language_model']['variant'],**data_cfg)
        self.prompt_builder=dm
        self.tokenizer=dm.tokenizer
        self.scene_cfg=load_scene_checkpoint(str(model_cfg['scene_encoder_checkpoint']))['cfg']
        self.model=MineVLAModel(cfg_data_module=cfg['data_module'],processor=processor,
                               cache_dir=None,**model_cfg)
        ckpt=read_checkpoint(self.checkpoint_path)
        if not isinstance(ckpt,dict) or 'state_dict' not in ckpt:
            raise ValueError('Expected full Lightning .ckpt with state_dict')
        self.model.load_state_dict(ckpt['state_dict'],strict=True)
        self.epoch=ckpt.get('epoch'); self.global_step=ckpt.get('global_step')
        del ckpt
        self.model.to(self.device).eval()
        if hasattr(self.model.llm,'gradient_checkpointing_disable'):
            self.model.llm.gradient_checkpointing_disable()
        print('[MineVLA] strict checkpoint loaded: {} epoch={} step={}'.format(
            self.checkpoint_path,self.epoch,self.global_step),flush=True)

    def prepare_batch(self,camera_bgr,bev,measurement):
        t=time.perf_counter()
        pixels,jpeg=image_input(camera_bgr)
        state=scene_state(measurement,self.scene_cfg)
        targets=np.asarray([measurement['target_point'],measurement['target_point_next']],dtype=np.float32)
        if targets.shape!=(2,2) or not np.isfinite(targets).all():
            raise ValueError('Invalid navigation targets')
        prompt=prompt_text(measurement)
        dm=self.prompt_builder
        rendered=dm.prompt_before+prompt.replace('<image>',dm.image_placeholder,1)+dm.prompt_after
        ids=torch.tensor(self.tokenizer(rendered,add_special_tokens=False)['input_ids'],dtype=torch.long)
        if int((ids==dm.img_id).sum())!=512 or int((ids==dm.tp_id).sum())!=2:
            raise ValueError('Online prompt has incorrect visual/target placeholder count')
        batch=dict(camera_images=pixels,ego_state=torch.from_numpy(state[None]),
                   target_points=torch.from_numpy(targets[None]),
                   prompt_ids=ids[None],prompt_lengths=torch.tensor([len(ids)],dtype=torch.long))
        if self.model.bev_enabled:
            if bev is None or bev.shape!=(3,200,200) or bev.dtype!=np.float32 or not np.isfinite(bev).all():
                raise ValueError('Invalid online BEV')
            batch['lidar_bev']=torch.from_numpy(bev[None])
        elif bev is not None:
            raise ValueError('No-BEV checkpoint must not receive a LiDAR BEV array')
        batch={k:v.to(self.device) for k,v in batch.items()}
        return batch,prompt,state,jpeg,(time.perf_counter()-t)*1000.

    @torch.inference_mode()
    def infer(self,batch,generate_language):
        """The exact three stages of MineVLAModel.forward, with separate timing.

        Language generation receives the SAME prefix as the action queries, but
        action output is finalized before autoregression. No extra visual pass.
        CUDA events profile GPU stages; synchronized wall times profile full model.
        """
        model=self.model
        torch.cuda.synchronize(self.device)
        t=time.perf_counter()
        events={}; handles=[]
        def event(name,side):
            e=torch.cuda.Event(enable_timing=True); e.record()
            events.setdefault(name,{})[side]=e
        def attach(module,name,start=True,end=True):
            if start:
                handles.append(module.register_forward_pre_hook(lambda m,args: event(name,'start')))
            if end:
                handles.append(module.register_forward_hook(lambda m,args,out: event(name,'end')))
        if self.profile:
            # Start at ViT and finish after mlp1, including the intervening pixel shuffle.
            if hasattr(model.vision,'vision_model') and hasattr(model.vision,'mlp1'):
                attach(model.vision.vision_model,'vision_encoder_ms',end=False)
                attach(model.vision.mlp1,'vision_encoder_ms',start=False)
            if model.scene_encoder is not None: attach(model.scene_encoder,'scene_encoder_ms')
            if model.bev_encoder is not None: attach(model.bev_encoder,'bev_encoder_ms')
        lang=None; token_count=None; eos_reached=None
        try:
            with torch.cuda.amp.autocast(enabled=self.bf16,dtype=torch.bfloat16):
                if self.profile: event('observation_embedding_ms','start')
                rows,nq=model._base_rows(batch)
                if self.profile:
                    event('observation_embedding_ms','end'); event('action_inference_ms','start')
                hidden=model._decode(rows)
                pred=model._action_predictions(hidden,rows,nq)
                if self.profile: event('action_inference_ms','end')
                path=pred['route'].float().cpu().numpy()[0]
                waypoints=pred['speed_wps'].float().cpu().numpy()[0]
                torch.cuda.synchronize(self.device)
                action_wall=(time.perf_counter()-t)*1000.
                lang_wall=0.
                if generate_language:
                    start=time.perf_counter()
                    row=rows[0]
                    result=model.llm.generate(inputs_embeds=row.unsqueeze(0),
                        attention_mask=torch.ones(1,len(row),dtype=torch.long,device=row.device),
                        do_sample=False,max_new_tokens=model.max_language_tokens,
                        eos_token_id=model.eos_id,pad_token_id=model.pad_id,use_cache=True)
                    raw=result[0].detach().cpu().tolist()
                    lang=self.tokenizer.decode(raw,skip_special_tokens=True)
                    token_count=len(raw); eos_reached=model.eos_id in raw
                    torch.cuda.synchronize(self.device)
                    lang_wall=(time.perf_counter()-start)*1000.
        finally:
            for h in handles: h.remove()
        if path.shape!=(20,2) or waypoints.shape!=(10,2) or not all(np.isfinite(a).all() for a in (path,waypoints)):
            raise ValueError('Nonfinite or invalid MineVLA trajectory output')
        timings={k:None for k in ('vision_encoder_ms','scene_encoder_ms','bev_encoder_ms','observation_embedding_ms','action_inference_ms')}
        for k,v in events.items():
            if 'start' in v and 'end' in v:
                timings[k]=float(v['start'].elapsed_time(v['end']))
        timings.update(action_model_wall_ms=action_wall,language_generation_ms=lang_wall,
                       model_total_ms=(time.perf_counter()-t)*1000.)
        return path,waypoints,lang,token_count,eos_reached,timings


def write_json(path,doc):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)
    tmp.replace(path)


class RunRecorder:
    """Per-route output; all file stems are CARLA sensor frame IDs, not local counters."""
    TIME_FIELDS=('frame_id','step','sim_time_s','generated_language','sensor_saved','bev_preprocess_ms',
                 'image_state_prompt_ms','vision_encoder_ms','scene_encoder_ms','bev_encoder_ms',
                 'observation_embedding_ms','action_inference_ms','action_model_wall_ms',
                 'language_generation_ms','model_total_ms','total_inference_ms')
    TRAJ_FIELDS=('frame_id','step','sim_time_s','x_m','y_m','z_m','roll_deg','pitch_deg','yaw_deg',
                 'speed_mps','desired_speed_mps','steer','throttle','brake','force_move','prediction_available')
    def __init__(self,root,options,meta):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=False)
        self.options=dict(options); self.n_frames=0; self.n_predictions=0; self.n_language=0; self.n_sensor=0
        self.n_topdown=0
        folders={'rgb':'SAVE_RGB','rgb_topdown':'SAVE_TOPDOWN_RGB','lidar_bev':'SAVE_BEV_NPZ','lidar_bev_png':'SAVE_BEV_PNG',
                 'predictions':'SAVE_PREDICTIONS','language':'SAVE_LANGUAGE','measurements':'SAVE_MEASUREMENTS',
                 'boxes':'SAVE_BOUNDING_BOXES','lidar_raw':'SAVE_RAW_LIDAR'}
        for name,option in folders.items():
            if options.get(option,False): (self.root/name).mkdir()
        write_json(self.root/'inference_config.json',meta)
        if meta.get('mine_bev_enabled',True):
            write_json(self.root/'bev_config.json',BEV_CONFIG)
        self.files=[]
        self.times=self._csv('inference_times.csv',self.TIME_FIELDS) if options['SAVE_INFERENCE_TIME'] else None
        self.traj=self._csv('trajectory.csv',self.TRAJ_FIELDS) if options['SAVE_ACTUAL_TRAJECTORY'] else None

    def _csv(self,name,fields):
        f=(self.root/name).open('w',newline='',encoding='utf-8'); self.files.append(f)
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); f.flush()
        return w

    def save(self,common,measurement,control,prediction,language,timing,jpeg,bev,boxes,raw_lidar,save_sensor,topdown_jpeg=None):
        stem='{:08d}'.format(common['frame_id']); opt=self.options
        if save_sensor and opt.get('SAVE_TOPDOWN_RGB',False) and not topdown_jpeg:
            raise ValueError('Missing synchronized top-down RGB for frame {}'.format(stem))
        self.n_frames+=1
        if opt['SAVE_MEASUREMENTS']:
            write_json(self.root/'measurements'/(stem+'.json'),dict(common,**measurement,control=control))
        if prediction is not None:
            self.n_predictions+=1
            if opt['SAVE_PREDICTIONS']:
                write_json(self.root/'predictions'/(stem+'.json'),dict(common,**prediction))
        if language is not None:
            self.n_language+=1
            if opt['SAVE_LANGUAGE']:
                write_json(self.root/'language'/(stem+'.json'),dict(common,**language))
        if save_sensor:
            self.n_sensor+=1
            if opt['SAVE_RGB'] and jpeg is not None:
                (self.root/'rgb'/(stem+'.jpg')).write_bytes(jpeg)
            if opt.get('SAVE_TOPDOWN_RGB',False):
                (self.root/'rgb_topdown'/(stem+'.jpg')).write_bytes(topdown_jpeg)
                self.n_topdown+=1
            if opt['SAVE_BEV_NPZ'] and bev is not None:
                np.savez_compressed(self.root/'lidar_bev'/(stem+'.npz'),bev=bev,
                    config_sha256=np.asarray(hashlib.sha256(json.dumps(BEV_CONFIG,sort_keys=True,allow_nan=False).encode('utf-8')).hexdigest()))
            if opt['SAVE_BEV_PNG'] and bev is not None:
                rgb=np.rint(np.clip(bev.transpose(1,2,0),0,1)*255).astype(np.uint8)
                Image.fromarray(rgb,'RGB').save(self.root/'lidar_bev_png'/(stem+'.png'))
            if opt['SAVE_BOUNDING_BOXES']:
                write_json(self.root/'boxes'/(stem+'.json'),dict(common,**boxes))
            if opt['SAVE_RAW_LIDAR'] and raw_lidar is not None:
                np.savez_compressed(self.root/'lidar_raw'/(stem+'.npz'),xyz=raw_lidar.astype(np.float32))
        if self.times is not None and timing is not None:
            self.times.writerow(dict(common,**timing))
        if self.traj is not None:
            pose=measurement['ego_matrix']; angles=measurement['rotation_deg']
            self.traj.writerow(dict(common,x_m=pose[0][3],y_m=pose[1][3],z_m=pose[2][3],
                roll_deg=angles['roll'],pitch_deg=angles['pitch'],yaw_deg=angles['yaw'],
                speed_mps=measurement['speed'],desired_speed_mps=control['desired_speed_mps'],
                steer=control['steer'],throttle=control['throttle'],brake=control['brake'],
                force_move=control['force_move'],prediction_available=prediction is not None))
        # CSV remains useful if the evaluator terminates a failed route.
        for f in self.files: f.flush()

    def close(self):
        for f in self.files:
            if not f.closed: f.close()
        write_json(self.root/'inference_summary.json',dict(control_frames=self.n_frames,
            prediction_frames=self.n_predictions,language_frames=self.n_language,sensor_frames=self.n_sensor,
            topdown_rgb_frames=self.n_topdown,
            note='Official driving scores are saved by the Leaderboard evaluator, not by this recorder.'))
