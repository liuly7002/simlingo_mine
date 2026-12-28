import os
import sys
from pathlib import Path

# Support both `python -m simlingo_training.train` and direct script execution.
# Keep the repository importable for Lightning's DDP children after Hydra chdir.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_pythonpath = os.environ.get('PYTHONPATH', '').split(os.pathsep)
if _PROJECT_ROOT not in _pythonpath:
    os.environ['PYTHONPATH'] = os.pathsep.join([_PROJECT_ROOT] + [p for p in _pythonpath if p])

import hydra

from omegaconf import OmegaConf
import torch
import wandb

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary, ThroughputMonitor
from pytorch_lightning.loggers import CSVLogger, WandbLogger, TensorBoardLogger
from transformers import AutoProcessor, AutoTokenizer

from simlingo_training.utils.logging_project import setup_logging, sync_wandb

from simlingo_training.config import TrainConfig
from simlingo_training.callbacks.visualise import VisualiseCallback


def train_minevla(cfg):
    """Train the MineVLA configuration without legacy dataset/visualization assumptions."""
    from pathlib import Path
    from inspect import signature
    if cfg.gpus < 1:
        raise ValueError('MineVLA training requires at least one GPU')
    if cfg.strategy != 'ddp':
        raise ValueError('Initial MineVLA configuration uses Lightning DDP')
    processor = AutoTokenizer.from_pretrained(cfg.model.vision_model.variant,
                                            trust_remote_code=True,local_files_only=True)
    data_module = hydra.utils.instantiate(cfg.data_module,processor=processor,
        encoder_variant=cfg.model.vision_model.variant,llm_variant=cfg.model.language_model.variant,_recursive_=False)
    model = hydra.utils.instantiate(cfg.model,cfg_data_module=cfg.data_module,
                                    processor=processor,cache_dir=None,_recursive_=False)
    if cfg.resume and cfg.checkpoint is not None:
        raise ValueError('Use either full VLA weight initialization or Lightning resume, not both')
    if cfg.checkpoint is not None:
        kw = {'map_location':'cpu'}
        if 'weights_only' in signature(torch.load).parameters:
            kw['weights_only'] = False
        state = torch.load(cfg.checkpoint,**kw)
        model.load_state_dict(state.get('state_dict',state),strict=True)
    resume_path = cfg.resume_path if cfg.resume else None
    if cfg.resume and (not resume_path or not Path(resume_path).is_file()):
        raise FileNotFoundError('MineVLA resume checkpoint: {}'.format(resume_path))
    print(OmegaConf.to_yaml(cfg,resolve=True),flush=True)
    print('Run output:',os.getcwd(),flush=True)
    loggers = [CSVLogger(save_dir='.',name='csv')]
    if cfg.enable_wandb:
        if cfg.debug:
            os.environ['WANDB_MODE']='offline'
        loggers.append(WandbLogger(project=cfg.wandb_project,name=cfg.wandb_name,
                         config=OmegaConf.to_container(cfg,resolve=True,throw_on_missing=True)))
    callbacks = [
        pl.callbacks.ModelCheckpoint(dirpath='./checkpoints',filename='epoch-{epoch:02d}',
            monitor='val/loss',mode='min',save_top_k=1,save_last=True,
            every_n_epochs=cfg.val_every_n_epochs,auto_insert_metric_name=False),
        LearningRateMonitor(logging_interval='step'),ModelSummary(max_depth=3)]
    # Legacy VisualiseCallback expects the old DrivingExample and runs full language
    # sampling at every selected step. Do not call it with the new MineVLA batch.
    trainer = Trainer(accelerator='gpu',devices=cfg.gpus,
        strategy=pl.strategies.DDPStrategy(find_unused_parameters=False) if cfg.gpus>1 else 'auto',
        benchmark=True,precision=cfg.precision,callbacks=callbacks,logger=loggers,
        gradient_clip_val=0.3,max_epochs=cfg.max_epochs,
        accumulate_grad_batches=cfg.mine_accumulate_grad_batches,
        limit_train_batches=cfg.mine_limit_train_batches,limit_val_batches=cfg.mine_limit_val_batches,
        check_val_every_n_epoch=cfg.val_every_n_epochs,log_every_n_steps=20)
    trainer.fit(model,data_module,ckpt_path=resume_path)
    if cfg.enable_wandb:
        wandb.finish()


@hydra.main(config_path=f"config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)

    # New MineVLA mode; original experiments still execute the original code below.
    if cfg.model._target_ == 'simlingo_training.models.minevla.MineVLAModel':
        cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"
        return train_minevla(cfg)

    # turn off wandb uploading when in debug mode
    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"
    
    cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"
    
    processor = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
    model_type_name = cfg.model.vision_model.variant.split('/')[1]
    cache_dir = None #f"pretrained/{(model_type_name)}"
    
    data_module = hydra.utils.instantiate(
        cfg.data_module, 
        processor=processor,
        encoder_variant=cfg.model.vision_model.variant,
        llm_variant=cfg.model.language_model.variant,
        _recursive_=False
    )
    
    model = hydra.utils.instantiate(
        cfg.model,
        cfg_data_module=cfg.data_module,
        processor=processor,
        cache_dir=cache_dir,
        _recursive_=False
        )

    if cfg.checkpoint is not None:
        if os.path.isdir(cfg.checkpoint):
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
            state_dict = get_fp32_state_dict_from_zero_checkpoint(cfg.checkpoint)
        else:
            state_dict = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(state_dict)

        
    # print config
    print(OmegaConf.to_yaml(cfg))
    os.environ["WANDB_DISABLE_CODE"] = "True"
    
    if cfg.overfit > 0:
        overfit = cfg.overfit
        
    # setup logging
    setup_logging(cfg)

    # resume training
    resume_path = cfg.resume_path
    resume_wandb = False

    # if folder for this experiment does not exist set resume to true
    # to create necessary folders to resume wandb logging later
    if resume_path is not None and not os.path.exists(resume_path):
        resume_wandb = True
    elif resume_path is not None and os.path.exists(resume_path) and cfg.resume:
        resume_wandb = True

    if resume_path is not None and os.path.exists(resume_path) and cfg.resume:
        resume_path = resume_path
    else:
        resume_path = None

    # setup lightning logger
    loggers = []
    # csvlogger = CSVLogger("log/", "CSVLogger")
    # loggers.append(csvlogger)
    # csvlogger = None

    wandblogger = WandbLogger(
        project=cfg.wandb_project,
        id=cfg.wandb_name,
        name=cfg.wandb_name,
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        resume=resume_wandb,
    )
    wandblogger.watch(model)
    loggers.append(wandblogger)

    strategy = cfg.strategy
    if strategy == "deepspeed_stage_2":
        strategy = pl.strategies.DeepSpeedStrategy(
            stage=2, loss_scale=cfg.fp16_loss_scale, logging_batch_size_per_gpu=cfg.data_module.batch_size
        )

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=-1,
        monitor=None,
        dirpath="./checkpoints",
        filename="{epoch:03d}",
        save_last=True,
        every_n_epochs=cfg.val_every_n_epochs,
        # every_n_train_steps=cfg.val_check_interval,
    )

    lr_monitor = LearningRateMonitor(logging_interval='step')
    model_summary = ModelSummary(max_depth=3)
    callbacks=[
        checkpoint_callback, 
        model_summary, 
        # ThroughputMonitor(batch_size_fn=lambda batch: batch.driving_input.camera_images.size(0)), 
        VisualiseCallback(interval=1000, val_interval=1000)
    ]
    if not cfg.debug: 
        callbacks.append(lr_monitor)
    
    print(f"Number of GPUS: {cfg.gpus}")
    overfit = 0
    
    if cfg.gpus >= 1:
        trainer = Trainer(
            accelerator="gpu",
            benchmark=True,
            callbacks=callbacks,
            devices=cfg.gpus,
            # enable_checkpointing=False,
            gradient_clip_val=0.3,
            # gradient_clip_algorithm="value",
            # log_every_n_steps=10,
            logger=loggers,
            # max_steps=cfg.max_steps,
            precision=cfg.precision,
            strategy=strategy,
            sync_batchnorm=True,
            # use_distributed_sampler=False,
            max_epochs=cfg.max_epochs,
            overfit_batches=overfit,
            check_val_every_n_epoch=cfg.val_every_n_epochs,
            # val_check_interval=cfg.val_check_interval,
        )

    trainer.fit(model, data_module, ckpt_path=resume_path)
    wandb.finish()

if __name__ == "__main__":
    main()
