# 测试阶段

## 一、数据集收集 & 数据处理

### 1.1 收集数据

使用如下命令来收集数据：

```bash
conda activate simlingo
./start.sh
python data_collection.py
```

```text
备注1：start.sh 中需要修改的内容如下：
export CARLA_ROOT=/home/kemove/ll/simlingo/carla0915     # carla 0.9.15版本的根目录
export WORK_DIR=/home/kemove/ll/simlingo_liulei          # 当前项目的根目录

备注2：data_collection.py 中需要修改的内容如下：
    code_root   = r"/home/kemove/ll/simlingo_liulei"                  # 修改位置1：项目根目录
    carla_root  = "/home/kemove/ll/simlingo/carla0915"                # 修改位置2：carla根目录
    root_folder = r"/home/kemove/ll/database/"                        # 修改位置3：数据集存放的根目录

    route_folder = f"/home/kemove/ll/data/simlingo"                   # 修改位置4：收集路线文件(.xml)存放的位置
    
        routes = ["/home/kemove/ll/A论文/露天矿山VLA/data/simlingo/mine_train/1tu3_wandao.xml"]  # 修改位置5：收集路线文件(.xml)存放的位置
```


## 二、网络训练 & 闭环评估

### 2.1 实验配置

编辑 `simlingo_training/config/config.yaml` 的 defaults 中唯一 `experiment` 项：

完整网络为以下配置
```yaml
defaults:
  - train_base
  - model/language_model: llm
  - experiment: minevla
```

消融实验一、无 LiDAR BEV 为以下配置
```yaml
defaults:
  - train_base
  - model/language_model: llm
  - experiment: minevla_no_bev
```

消融实验二、无 Scene Encoder 为以下配置
```yaml
defaults:
  - train_base
  - model/language_model: llm
  - experiment: minevla_no_scene
```



### 2.2 训练

训练默认三卡、每卡 batch 2、梯度累积 2、有效 batch 12、LR 3e-5、15 epochs、seed 9876、BF16、LoRA rank 32。

```bash
conda activate simlingo
cd /media/kemove/8T/ll/2/simlingo_mine
CUDA_VISIBLE_DEVICES=0,1,2 python simlingo_training/train.py
```

每次只改 experiment 一项即可切换训练("2.1 实验配置"所示)，命令不变。

新实验从相同 InternVL2-1B 初始化，而非已有完整 MineVLA 的 checkpoint。

Scene Encoder 开启时复用 `best_encoder.pt` 的预训练权重；关闭时不创建 Scene Encoder 和 Scene Projector、不拼接 Scene Token、不加载该权重到模型，但现有代码仍读取同一文件中的配置元数据来保持20维 Ego State 的归一化和冻结视觉模型的精度一致，所以仍需保留 `best_encoder.pt`（无须再次进行对比学习）。

No-BEV 不实例化 BEV Encoder，不读取 BEV 或构建占位输入，不拼接25个 BEV Token。

训练结果存放目录为 `/media/kemove/8T/ll/2/outputs/<训练时间>_<训练输出目录后缀>/`，最佳验证 `val/loss` 权重在 `checkpoints/epoch-XX.ckpt`，另外保存了最新一次训练的模型文件为 `last.ckpt`。CSV 路径 `csv/version_0/metrics.csv`；保留 `.hydra/config.yaml` 供闭环推理读取。训练结束时确认最佳 checkpoint，不要将 `last.ckpt` 误当作最佳权重。

### 2.3 闭环评估与结果可视化

在 `start_eval_simlingo.py` 开头的 `CHECKPOINTS` 字典中，各填入最佳 `.ckpt` 的实际绝对路径（默认 None，防止误用其他实验权重）；每个模型权重路径只需设置一次，之后切换 `experiment` 即可自动使用对应 checkpoint 和输出目录。评估读取权重所属训练目录的 `.hydra/config.yaml`，检查两个模态开关、数据配置与所选实验一致，并在 Agent 中 strict=True 加载真实权重。

```bash
# 闭环评估
python start_eval_simlingo.py
# 对闭环评估保存的结果进行可视化(主要是将path和speed waypoints绘制到鸟瞰图上)
python visualize_minevla_trajectories.py
```

闭环评估的时候默认 GPU 0/1/2、全部验证 XML、seed 1。

No-BEV 不注册 LiDAR、拼接扫描或栅格化，不保存 LiDAR BEV。其它两组照常注册 LiDAR。

结果独立保存至 `/media/kemove/8T/ll/2/outputs/minevla_closed_loop/` 下表列子目录。

可视化根据 experiment 自动选择目录，绿色为 Path 点、红色为 Speed Waypoints 点。若仅处理某个记录目录，可手动设置可视化脚本 `INPUT_ROOT`。

