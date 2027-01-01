"""MineVLA data path, separate from the legacy Dreamer/QA/bucket datasets.

Reuse the original BaseDataset geometry functions and InternVL image preprocessing.
The on-disk contract is the actual output of 05/06/generate_lidar_bev.py.
"""
import importlib.util
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from imgaug import augmenters as ia
from pytorch_lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from simlingo_training.dataloader.dataset_base import BaseDataset
from simlingo_training.utils.internvl2_utils import preprocess_image_batch, get_num_image_tokens_per_patch
from simlingo_training.utils.minevla_io import (load_scene_checkpoint, scene_state, route_valid,
    read_json, load_bev_config, load_bev, read_language)

MANIFEST_VERSION = 'mine-complexity-binary-v2'
COMMANDS = {1:'turn left at the next junction', 2:'turn right at the next junction',
            3:'continue straight at the next junction', 4:'follow the intended haul-road path',
            5:'move left as instructed', 6:'move right as instructed'}


def photometric_augmenter(prob):
    # The original SimLingo photometric operations, minus ElasticTransformation.
    return ia.Sequential([
        ia.Sometimes(prob, ia.GaussianBlur((0, 1.0))),
        ia.Sometimes(prob, ia.AdditiveGaussianNoise(loc=0, scale=(0., .05*255), per_channel=.5)),
        ia.Sometimes(prob, ia.Dropout((.01, .1), per_channel=.5)),
        ia.Sometimes(prob, ia.Multiply((1/1.2, 1.2), per_channel=.5)),
        ia.Sometimes(prob, ia.LinearContrast((1/1.2, 1.2), per_channel=.5)),
        ia.Sometimes(prob, ia.Grayscale((0., .5))),
    ], random_order=True)


def frame_index(folder, suffixes):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for p in sorted(folder.iterdir()):
        suffix = next((s for s in suffixes if p.name.endswith(s)), None)
        if not p.is_file() or suffix is None or not p.name[:-len(suffix)].isdigit():
            continue
        i = int(p.name[:-len(suffix)])
        if i in result:
            # Match scene pretraining: prefer gz over plain json for duplicate measurement.
            old = result[i]
            if {old.name.endswith('.json.gz'), p.name.endswith('.json.gz')} == {True, False} and (old.name.endswith('.json') or p.name.endswith('.json')):
                if p.name.endswith('.json.gz'):
                    result[i] = p
                continue
            raise ValueError('Duplicate frame {}: {} / {}'.format(i, old,p))
        result[i] = p
    return result


def measurement_stem(path):
    return path.name.split('.')[0]


def prompt_text(m):
    c, nc = int(m['command']), int(m['next_command'])
    if c not in COMMANDS or nc not in COMMANDS:
        raise ValueError('Unknown navigation command')
    nav = COMMANDS[c]
    if nc != c:
        nav += '; then '+COMMANDS[nc]
    return ('<image>\nCurrent speed: {:.1f} m/s. Navigation: {}. '
            'Target waypoints: <TARGET_POINT><TARGET_POINT>. '
            'Predict the driving trajectory. When providing an explanation, describe the scene, '
            'assess risks, reason about driving behavior, and give a driving decision.').format(float(m['speed']),nav)


class MineDataset(BaseDataset):
    """Reuse geometry, not BaseDataset.__init__ (old Town/bucket discovery)."""
    def __init__(self, split, base_dataset):
        Dataset.__init__(self)
        self.split = split
        cfg = dict(base_dataset)
        self.cfg = cfg
        self.root = Path(cfg['data_path']).expanduser().resolve()
        self.scene_cfg = load_scene_checkpoint(str(cfg['scene_encoder_checkpoint']))['cfg']
        self.num_route_points = int(cfg['num_route_points'])
        if self.num_route_points != 20 or int(cfg['hist_len']) != 1 or int(cfg['pred_len']) != 11:
            raise ValueError('MineVLA expects 1 image, 20 path points and 10 future speed waypoints')
        if cfg['img_shift_augmentation'] or not cfg['cut_bottom_quarter'] or cfg['use_1d_wps']:
            raise ValueError('MineVLA requires no geometric shift, original crop, and 2D speed waypoints')
        self.augment = split == 'train' and bool(cfg['img_augmentation'])
        self.tfs = None  # initialize separately in each worker
        self.samples = []
        counts = Counter()
        root = self.root/split
        if not root.is_dir():
            raise FileNotFoundError(root)
        for route in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')):
            if not route_valid(route):
                counts['rejected_routes'] += 1
                continue
            counts['accepted_routes'] += 1
            rel = '{}/{}'.format(split, route.name)
            rgb = frame_index(route/'rgb', ('.jpg',))
            ms = frame_index(route/'measurements', ('.json.gz','.json'))
            if not rgb or not ms:
                raise ValueError('{}: no numbered RGB/measurements'.format(route))
            manifest = read_json(route/'scene_complexity.json')
            if manifest.get('route') != rel or manifest.get('version') != MANIFEST_VERSION or not np.isclose(manifest.get('frame_dt_s',-1), .25):
                raise ValueError('{}: invalid binary scene manifest'.format(route))
            frames = manifest.get('frames')
            if not isinstance(frames,dict) or set(frames) != {p.stem for p in rgb.values()}:
                raise ValueError('{}: manifest/RGB frame list mismatch'.format(route))
            use_bev = bool(cfg['mine_bev_enabled'])
            bev_sha = load_bev_config(route/'lidar_bev'/'bev_config.json') if use_bev else None
            for i,p in sorted(rgb.items()):
                if i < int(cfg['skip_first_n_frames']):
                    continue
                ids = range(i, i+11)
                if not all(j in ms for j in ids):
                    counts['incomplete_windows'] += 1
                    continue
                rec = frames[p.stem]
                flag = rec.get('needs_language')
                if rec.get('frame_id') != i or type(flag) is not bool or rec.get('scene_type') != ('complex' if flag else 'simple'):
                    raise ValueError('{}: invalid manifest record {}'.format(route,p.stem))
                bev_path = route/'lidar_bev'/(p.stem+'.npz')
                if use_bev and not bev_path.is_file():
                    raise FileNotFoundError('Missing aligned BEV: {}'.format(bev_path))
                answer = None
                if flag:
                    counts['complex'] += 1
                    label_path = route/'language_labels'/(p.stem+'.json')
                    answer, status = read_language(label_path,i,rel,bool(cfg['mine_use_review_labels']))
                    counts['language_'+status] += 1
                    if status == 'missing' and cfg['mine_require_all_language_labels']:
                        raise FileNotFoundError(label_path)
                else:
                    counts['simple'] += 1
                self.samples.append((str(p), tuple(str(ms[j]) for j in ids), str(bev_path), bev_sha, answer, flag))
        if not self.samples:
            raise RuntimeError('No valid {} samples'.format(split))
        # Limit is a debug-only deterministic subset; no route-level split is changed.
        limit = int(cfg['mine_sample_limit'])
        if limit > 0 and len(self.samples) > limit:
            rng = np.random.default_rng(9876)
            idx = sorted(rng.choice(len(self.samples), limit, replace=False))
            self.samples = [self.samples[i] for i in idx]
        self.language_count = sum(s[4] is not None for s in self.samples)
        self.counts = dict(counts)
        print('[MineVLA {}] {} | selected={} language-supervised={}'.format(split,dict(counts),len(self.samples),self.language_count),flush=True)
        if counts['language_missing']:
            print('[MineVLA {}] WARNING: {} missing complex labels; action supervision retained.'.format(split,counts['language_missing']),flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        cv2.setNumThreads(0)
        image_path, ms, bev_path, bev_sha, answer, complex_flag = self.samples[index]
        measures = [read_json(p) for p in ms]
        current = measures[0]
        # Original SimLingo ego_matrix transform; precisely t=0.25 ... 2.5 s.
        waypoints = np.asarray(self.get_waypoints(measures)[1:], dtype=np.float32)
        adjusted = np.asarray(current['route'], dtype=np.float32)
        if adjusted.ndim != 2 or adjusted.shape[1] != 2 or not len(adjusted):
            raise ValueError('{}: invalid adjusted route'.format(ms[0]))
        # Original load_route's route_adjusted = equal_spacing_route(route), 0 ... 19 m.
        path = np.asarray(self.equal_spacing_route(adjusted),dtype=np.float32)
        target = np.asarray([current['target_point'],current['target_point_next']],dtype=np.float32)
        if waypoints.shape != (10,2) or path.shape != (20,2) or target.shape != (2,2) or not all(np.isfinite(a).all() for a in (waypoints,path,target)):
            raise ValueError('{}: invalid trajectory or target shape'.format(ms[0]))
        state = scene_state(current,self.scene_cfg)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Unreadable RGB: {}'.format(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.augment:
            if self.tfs is None:
                self.tfs = photometric_augmenter(float(self.cfg['img_augmentation_prob']))
            image = self.tfs(image=image)
        # Exact crop from original BaseDataset and scene pretraining.
        h = image.shape[0]
        image = np.ascontiguousarray(image[:int(h-(h*4.8)//16)].transpose(2,0,1))
        sample = dict(image=image, ego_state=state, target_points=target,
                      speed_waypoints=waypoints, path=path, prompt=prompt_text(current),
                      answer=answer, complex=complex_flag, measurement_path=ms[0])
        if bev_sha is not None:
            sample['bev'] = load_bev(bev_path,bev_sha)
        return sample


class MineDataModule(LightningDataModule):
    """Plain split-based dataloaders; no Dreamer, legacy QA, buckets or geometry shift."""
    def __init__(self, base_dataset, processor, encoder_variant, llm_variant=None, predict=False, **cfg):
        super().__init__()
        self.base_dataset = dict(base_dataset)
        self.tokenizer = getattr(processor,'tokenizer',processor)
        self.encoder_variant = encoder_variant
        self.batch_size = int(cfg['batch_size'])
        self.num_workers = int(cfg['num_workers'])
        self.max_language_tokens = int(self.base_dataset['mine_max_language_tokens'])
        self.predict = predict
        if cfg.get('dreamer_dataset') is not None or cfg.get('qa_dataset') is not None or cfg.get('insteval_dataset') is not None or cfg.get('train_partitions') is not None or cfg.get('train_partitions_dreamer') is not None or cfg.get('use_global_img'):
            raise ValueError('Legacy datasets, buckets and global thumbnail must be disabled in MineVLA')
        self.tokenizer.add_tokens(['<TARGET_POINT>'], special_tokens=True)
        self.tp_id = self.tokenizer.convert_tokens_to_ids('<TARGET_POINT>')
        self.img_id = self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.eos_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        if self.pad_id is None or self.img_id is None or self.eos_id is None or self.tp_id is None or self.img_id == self.tokenizer.unk_token_id or self.eos_id == self.tokenizer.unk_token_id or self.tp_id == self.tokenizer.unk_token_id:
            raise ValueError('Tokenizer is missing required InternVL special tokens')
        self.image_count = 2 * get_num_image_tokens_per_patch(encoder_variant)
        if self.image_count != 512:
            raise ValueError('Expected 512 visual tokens, got {}'.format(self.image_count))
        # The repository used internlm2-chat, with the system prompt removed.
        # Read the actual local template rather than invoking snapshot_download on an absolute path.
        model_path = Path(encoder_variant)/'conversation.py'
        if not model_path.is_file():
            raise FileNotFoundError('Local InternVL conversation.py is required: {}'.format(model_path))
        spec = importlib.util.spec_from_file_location('_minevla_conversation',str(model_path))
        module = importlib.util.module_from_spec(spec)
        # dataclass in conversation.py may need its module registered.
        import sys
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        template = module.get_conv_template('internlm2-chat')
        # Store plain strings only: no dynamically imported object in worker pickle.
        sentinel = '__MINEVLA_USER_CONTENT__'
        template.append_message(template.roles[0],sentinel)
        template.append_message(template.roles[1],None)
        system = template.system_template.replace('{system_message}',template.system_message)+template.sep
        raw = template.get_prompt().replace(system,'',1)
        if raw.count(sentinel) != 1:
            raise ValueError('Unexpected local chat template')
        self.prompt_before,self.prompt_after = raw.split(sentinel)
        self.image_placeholder = '<img>'+'<IMG_CONTEXT>'*self.image_count+'</img>'

    def setup(self, stage=None):
        if self.predict:
            raise NotImplementedError('MineVLA uses its own train/validation path; closed-loop agent not modified here')
        if stage in (None,'fit'):
            if not hasattr(self,'train_dataset'):
                self.train_dataset = MineDataset('train',self.base_dataset)
            if not self.train_dataset.language_count:
                raise RuntimeError('No accepted complex language supervision in training set; check labels/review policy')
        if stage in (None,'fit','validate') and not hasattr(self,'val_dataset'):
            self.val_dataset = MineDataset('val',self.base_dataset)

    def _loader(self, dataset, train):
        return DataLoader(dataset,batch_size=self.batch_size,shuffle=train,drop_last=train,
                          num_workers=self.num_workers,pin_memory=True,
                          persistent_workers=self.num_workers>0,collate_fn=self.dl_collate_fn)

    def train_dataloader(self):
        return self._loader(self.train_dataset, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False)

    def dl_collate_fn(self, samples):
        # Same InternVL build_transform and dynamic_preprocess as the pretraining script.
        images = preprocess_image_batch([torch.from_numpy(s['image']) for s in samples],
                                         input_size=448,use_global_img=False,max_num_grid=2)['pixel_values']
        if tuple(images.shape[1:]) != (2,3,448,448):
            raise ValueError('Expected image tiles [B,2,3,448,448], got {}'.format(tuple(images.shape)))
        prompts=[]; answers=[]
        for s in samples:
            text = self.prompt_before+s['prompt'].replace('<image>',self.image_placeholder,1)+self.prompt_after
            ids = torch.tensor(self.tokenizer(text,add_special_tokens=False)['input_ids'],dtype=torch.long)
            if int((ids==self.img_id).sum()) != self.image_count or int((ids==self.tp_id).sum()) != 2:
                raise ValueError('Incorrect image/target placeholder count: {}'.format(s['measurement_path']))
            prompts.append(ids)
            if s['answer'] is None:
                # Zero length: no language target, not even EOS, for simple/review/missing.
                answers.append(torch.empty(0,dtype=torch.long))
            else:
                aid = self.tokenizer(s['answer'],add_special_tokens=False)['input_ids']+[self.eos_id]
                if len(aid)>self.max_language_tokens:
                    raise ValueError('Language label exceeds mine_max_language_tokens at {}; increase limit, do not truncate four fields'.format(s['measurement_path']))
                if self.tp_id in aid or self.img_id in aid:
                    raise ValueError('Reserved placeholder in language target')
                answers.append(torch.tensor(aid,dtype=torch.long))
        stack = lambda k: torch.from_numpy(np.stack([s[k] for s in samples]))
        batch = dict(camera_images=images, ego_state=stack('ego_state'),
                    target_points=stack('target_points'), path=stack('path'), speed_waypoints=stack('speed_waypoints'),
                    prompt_ids=pad_sequence(prompts,batch_first=True,padding_value=self.pad_id),
                    prompt_lengths=torch.tensor([len(x) for x in prompts]),
                    answer_ids=pad_sequence(answers,batch_first=True,padding_value=self.pad_id),
                    answer_lengths=torch.tensor([len(x) for x in answers]),
                    complex=torch.tensor([s['complex'] for s in samples],dtype=torch.bool),
                    measurement_path=[s['measurement_path'] for s in samples])
        if bool(self.base_dataset['mine_bev_enabled']):
            batch['lidar_bev'] = stack('bev')
        return batch
