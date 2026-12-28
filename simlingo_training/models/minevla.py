"""MineVLA: original visual tokens + behavior-aware scene token + LiDAR BEV.

Reuses the repository's original WaypointInputAdaptor and DrivingAdaptor (20 path
queries and 10 speed-waypoint queries). No Dreamer or language-action alignment
examples/losses. Language is auxiliary next-token supervision on selected complex
frames only. Action queries causally precede the teacher response, so driving
never consumes ground-truth language and uses the same context at inference.
"""
from types import SimpleNamespace

import pytorch_lightning as pl
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
import torch.distributed as dist

from simlingo_training.models.adaptors.adaptors import DrivingAdaptor, WaypointInputAdaptor
from simlingo_training.utils.minevla_io import load_scene_checkpoint, scene_module


class BEVEncoder(nn.Module):
    """Preserve a coarse 5x5 spatial grid; learn 25 geometry tokens, not RGB tokens."""
    def __init__(self, hidden_size, grid=5):
        super().__init__()
        self.grid = int(grid)
        if not 1 <= self.grid <= 13:
            raise ValueError('BEV grid must be 1..13 for the 200x200 input')
        layers = []
        for cin, cout in zip((3,32,64,128),(32,64,128,256)):
            layers += [nn.Conv2d(cin,cout,3,stride=2,padding=1,bias=False),
                       nn.GroupNorm(8,cout),nn.GELU()]
        self.encoder = nn.Sequential(*layers,nn.AdaptiveAvgPool2d((self.grid,self.grid)))
        self.projector = nn.Sequential(nn.Linear(256,hidden_size),nn.LayerNorm(hidden_size))
        self.position = nn.Parameter(torch.zeros(1,self.grid**2,hidden_size))
        nn.init.normal_(self.position,std=.02)

    def forward(self,x):
        if tuple(x.shape[1:]) != (3,200,200):
            raise ValueError('Expected BEV [B,3,200,200]')
        x = self.encoder(x).flatten(2).transpose(1,2)
        x = self.projector(x)
        return x+self.position.to(x.dtype)


def global_token_mean(loss_sum, count):
    """Normalize sparse language loss by global number of supervised tokens.

    DDP averages gradients, so compensate by world size. All ranks call the
    collective, including batches with zero language labels.
    """
    denom = count.detach().to(device=loss_sum.device,dtype=torch.float32).clone()
    world = 1
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(denom)
        world = dist.get_world_size()
    return loss_sum * world / denom.clamp_min(1)


class MineVLAModel(pl.LightningModule):
    def __init__(self, cfg_data_module, processor, cache_dir=None, **cfg):
        super().__init__()
        self.save_hyperparameters(ignore=['processor'])
        self.lr = float(cfg['lr'])
        self.weight_decay = float(cfg['weight_decay'])
        self.betas = tuple(cfg['betas'])
        self.pct_start = float(cfg['pct_start'])
        self.scene_enabled = bool(cfg['scene_encoder_enabled'])
        self.bev_enabled = bool(cfg['mine_bev_enabled'])
        self.language_weight = float(cfg['mine_language_loss_weight'])
        if cfg['speed_wps_mode'] != '2d' or not cfg['predict_route_as_wps']:
            raise ValueError('MineVLA retains the original 2D path/speed-waypoint heads')
        base = cfg_data_module['base_dataset']
        if bool(base['mine_bev_enabled']) != self.bev_enabled or str(base['scene_encoder_checkpoint']) != str(cfg['scene_encoder_checkpoint']):
            raise ValueError('Model and dataset modality/checkpoint configuration disagree')
        self.max_language_tokens = int(base['mine_max_language_tokens'])
        self.tokenizer = getattr(processor,'tokenizer',processor)
        self.tokenizer.add_tokens(['<TARGET_POINT>'],special_tokens=True)
        self.tp_id = self.tokenizer.convert_tokens_to_ids('<TARGET_POINT>')
        self.img_id = self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.eos_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        self.predict_language = False  # optional explanation generation; not an oracle complexity switch
        variant = str(cfg['vision_model']['variant'])
        lcfg = cfg['language_model']
        if variant != str(lcfg['variant']):
            raise ValueError('MineVLA shares one InternVL2 instance; vision/LLM paths must match')
        if not cfg['vision_model']['freeze']:
            raise ValueError('Freeze both ViT and mlp1 to preserve the pretrained Scene Encoder input space')
        checkpoint = load_scene_checkpoint(str(cfg['scene_encoder_checkpoint']))
        scene_cfg = checkpoint['cfg']
        self.visual_dtype = torch.bfloat16 if scene_cfg.get('BF16',True) else torch.float32
        from transformers import AutoModel
        # Load once; split vision and language modules instead of loading two full InternVL copies.
        intern = AutoModel.from_pretrained(variant,trust_remote_code=True,local_files_only=True,
                                          torch_dtype=self.visual_dtype)
        language = intern.language_model
        intern.language_model = None
        self.vision = intern.requires_grad_(False).eval()
        self.hidden_size = int(language.config.hidden_size)
        if self.hidden_size != 896:
            raise ValueError('Expected InternVL2-1B language embedding dimension 896')
        if bool(lcfg['lora']):
            from peft import LoraConfig, get_peft_model
            language = get_peft_model(language,LoraConfig(inference_mode=False,r=int(lcfg['lora_r']),
                       lora_alpha=int(lcfg['lora_alpha']),lora_dropout=float(lcfg['lora_dropout']),target_modules='all-linear'))
            # Keep adapter optimization in fp32 even if base weights were loaded in bf16.
            for p in language.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        else:
            language = language.float()
        self.llm = language
        if cfg.get('mine_gradient_checkpointing',False):
            self.llm.gradient_checkpointing_enable()
        self.scene_encoder = None
        self.scene_projector = None
        if self.scene_enabled:
            # Exact architecture used to train best_encoder.pt, not an approximate copy.
            self.scene_encoder = scene_module().SceneEncoder(896,20,scene_cfg['POOL'])
            self.scene_encoder.load_state_dict(checkpoint['encoder'],strict=True)
            self.scene_encoder.requires_grad_(False).eval()
            self.scene_projector = nn.Sequential(nn.Linear(256,896),nn.LayerNorm(896))
        self.bev_encoder = BEVEncoder(896,int(cfg['mine_bev_grid'])) if self.bev_enabled else None
        # Direct ego token is kept in both BSE-on and BSE-off variants, so later
        # removal of BSE does not remove access to elevation/pitch/roll.
        self.ego_projector = nn.Sequential(nn.Linear(20,896),nn.LayerNorm(896))
        self.wp_encoder = WaypointInputAdaptor(token_size=896,hidden_size=256,hidden_size2=512)
        self.driving = DrivingAdaptor(896,predict_route_as_wps=True,speed_wps_mode='2d')
        print('MineVLA: 512 raw visual tokens, {} scene token, {} BEV tokens, one ego token, two target point tokens, 30 driving queries'.format(int(self.scene_enabled),int(cfg['mine_bev_grid'])**2 if self.bev_enabled else 0),flush=True)

    def train(self,mode=True):
        super().train(mode)
        # Lightning .train() must not enable stochastic behavior in pretrained encoders.
        self.vision.eval()
        if self.scene_encoder is not None:
            self.scene_encoder.eval()
        return self

    def _causal_lm(self):
        return self.llm.get_base_model() if hasattr(self.llm,'get_base_model') else self.llm

    @torch.no_grad()
    def visual_tokens(self, images):
        if tuple(images.shape[1:]) != (2,3,448,448):
            raise ValueError('Expected [B,2,3,448,448]')
        b,n,c,h,w = images.shape
        # The scene pretraining path used a frozen BF16 InternVL vision model + mlp1.
        with torch.cuda.amp.autocast(enabled=False):
            v = self.vision.extract_feature(images.reshape(b*n,c,h,w).to(self.visual_dtype))
        v = v.reshape(b,-1,896)
        if v.shape[1] != 512:
            raise ValueError('Expected 512 visual tokens')
        return v

    def _base_rows(self,batch):
        """One observation-only prefix per sample; contains neither label nor complexity flag."""
        images = batch['camera_images']
        state = batch['ego_state']
        if tuple(state.shape) != (len(images),20):
            raise ValueError('Expected [B,20] ego state')
        visual = self.visual_tokens(images)
        extra = [self.ego_projector(state).unsqueeze(1)]
        if self.scene_enabled:
            with torch.no_grad(),torch.cuda.amp.autocast(enabled=False):
                z = self.scene_encoder(visual.float(),state.float())
            if tuple(z.shape) != (len(images),256):
                raise ValueError('Scene encoder must emit [B,256]')
            extra.append(self.scene_projector(z).unsqueeze(1))
        if self.bev_enabled:
            extra.append(self.bev_encoder(batch['lidar_bev']))
        targets = self.wp_encoder(batch['target_points'])
        queries = self.driving(SimpleNamespace(camera_images=images))['inputs']
        embed = self._causal_lm().get_input_embeddings()
        dtype = embed.weight.dtype
        rows = []
        for i,n in enumerate(batch['prompt_lengths'].tolist()):
            ids = batch['prompt_ids'][i,:n]
            img_mask = ids == self.img_id
            tp_mask = ids == self.tp_id
            if int(img_mask.sum())!=512 or int(tp_mask.sum())!=2:
                raise ValueError('Incorrect prompt visual/navigation placeholders')
            safe = ids.masked_fill(img_mask|tp_mask,0)
            if torch.any(safe<0) or torch.any(safe>=embed.num_embeddings):
                raise ValueError('Prompt ID outside language vocabulary')
            text = embed(safe).clone()
            text[img_mask] = visual[i].to(dtype)
            text[tp_mask] = targets[i].to(dtype)
            # Text and full raw visual sequence retained, plus independent modality tokens.
            # Action queries come BEFORE the teacher response (causal no-leakage contract).
            row = torch.cat([text]+[x[i].to(dtype) for x in extra]+[queries[i].to(dtype)],dim=0)
            rows.append(row)
        return rows,queries.shape[1]

    def _decode(self, rows):
        lens = torch.tensor([len(r) for r in rows],device=rows[0].device)
        padded = pad_sequence(rows,batch_first=True,padding_value=0.)
        mask = torch.arange(padded.shape[1],device=padded.device)[None,:] < lens[:,None]
        causal = self._causal_lm()
        # InternVL2-1B uses a Qwen2ForCausalLM. Avoid allocating full-vocabulary
        # logits for all 512 visual positions; project only supervised text states.
        result = causal.model(inputs_embeds=padded,attention_mask=mask.long(),
                              use_cache=False,return_dict=True)
        return result.last_hidden_state

    def _action_predictions(self, hidden, base_rows, n_queries):
        states = torch.stack([hidden[i,len(r)-n_queries:len(r)] for i,r in enumerate(base_rows)])
        return self.driving.get_predictions(states)

    def forward_loss(self,batch):
        rows,nq = self._base_rows(batch)
        embed = self._causal_lm().get_input_embeddings()
        answers = [batch['answer_ids'][i,:n] for i,n in enumerate(batch['answer_lengths'].tolist())]
        sequences = []
        for row,ids in zip(rows,answers):
            if ids.numel() and (torch.any(ids<0) or torch.any(ids>=embed.num_embeddings)):
                raise ValueError('Language target ID outside vocabulary')
            sequences.append(torch.cat((row,embed(ids)),dim=0) if ids.numel() else row)
        hidden = self._decode(sequences)
        pred = self._action_predictions(hidden,rows,nq)
        # Match original DrivingAdaptor loss: sum over xy, mean over waypoints/samples.
        route_loss = F.smooth_l1_loss(pred['route'].float(),batch['path'].float(),reduction='none').sum(-1).mean()
        speed_loss = F.smooth_l1_loss(pred['speed_wps'].float(),batch['speed_waypoints'].float(),reduction='none').sum(-1).mean()
        features=[]; labels=[]
        for i,(row,ids) in enumerate(zip(rows,answers)):
            if ids.numel():
                # Last query predicts the first answer token, then teacher-forced next tokens.
                features.append(hidden[i,len(row)-1:len(row)-1+len(ids)])
                labels.append(ids)
        head = self._causal_lm().get_output_embeddings()
        if features:
            h = torch.cat(features)
            y = torch.cat(labels)
            # Compute only supervised positions, in chunks to bound a single logits allocation.
            text_sum = h.new_zeros((),dtype=torch.float32)
            for start in range(0,len(y),128):
                logits = head(h[start:start+128]).float()
                text_sum = text_sum + F.cross_entropy(logits,y[start:start+128],reduction='sum')
            count = torch.tensor(y.numel(),device=hidden.device,dtype=torch.float32)
        else:
            # All-simple batches are valid. Keep a differentiable zero even with full LLM tuning.
            text_sum = head(hidden[0,len(rows[0])-1:len(rows[0])]).float().sum()*0.
            count = torch.zeros((),device=hidden.device,dtype=torch.float32)
        language_loss = global_token_mean(text_sum,count)
        total = route_loss+speed_loss+self.language_weight*language_loss
        return total,dict(path_loss=route_loss,speed_wps_loss=speed_loss,language_loss=language_loss,
                          language_tokens=count,language_samples=(batch['answer_lengths']>0).float().sum()),pred

    def _step(self,batch,mode):
        total,metrics,_ = self.forward_loss(batch)
        b = len(batch['camera_images'])
        self.log(mode+'/loss',total,on_step=mode=='train',on_epoch=True,prog_bar=True,sync_dist=True,batch_size=b)
        for k,v in metrics.items():
            self.log(mode+'/'+k,v,on_step=False,on_epoch=True,sync_dist=True,batch_size=b)
        return total

    def training_step(self,batch,batch_idx=0):
        return self._step(batch,'train')

    def validation_step(self,batch,batch_idx=0):
        return self._step(batch,'val')

    @torch.no_grad()
    def forward(self,batch,return_language=None,prompt_ids=None):
        """Observation-only inference interface. Optional explanation; no offline oracle.

        This is the neural forward interface, not yet the CARLA agent integration.
        """
        rows,nq = self._base_rows(batch)
        hidden = self._decode(rows)
        pred = self._action_predictions(hidden,rows,nq)
        want = self.predict_language if return_language is None else return_language
        language = ['']*len(rows)
        if want:
            for i,row in enumerate(rows):
                result = self.llm.generate(inputs_embeds=row.unsqueeze(0),
                    attention_mask=torch.ones(1,len(row),dtype=torch.long,device=row.device),
                    do_sample=False,max_new_tokens=self.max_language_tokens,
                    eos_token_id=self.eos_id,pad_token_id=self.pad_id,use_cache=True)
                language[i] = self.tokenizer.decode(result[0],skip_special_tokens=True)
        return pred['speed_wps'],pred['route'],language

    def configure_optimizers(self):
        optimizer = AdamW((p for p in self.parameters() if p.requires_grad),lr=self.lr,
                          weight_decay=self.weight_decay,betas=self.betas)
        steps = int(self.trainer.estimated_stepping_batches)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=self.lr,total_steps=max(steps,1),pct_start=self.pct_start)
        return {'optimizer':optimizer,'lr_scheduler':{'scheduler':scheduler,'frequency':1,'interval':'step'}}
