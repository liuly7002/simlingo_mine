
# 一、数据预处理相关

## 1. 关于语言标签的生成

### 1.1 复杂、简单驾驶场景判断

```bash
# 先运行该脚本生成复杂、简单驾驶场景的确认，生成二分类文件，因为我们后续只针对复杂驾驶场景进行生成语言
# 该脚本会在每条收集路线的文件夹的内部生成一个sceen_complexity.json文件
python /media/kemove/8T/ll/2/scripts/select_complex_scenes.py
```

### 1.2 终端一执行 "QWen2.5-VL-72B-Instruct-AWQ" 视觉语言模型
```bash
bash /media/kemove/8T/ll/2/scripts/start_qwen_teacher.sh
```
### 1.3 终端二执行语言生成脚本
```bash
conda activate /media/kemove/8T/ll/2/envs/qwen_teacher

# 大概需要3.5天
# 该脚本会在每条收集路线的文件间内部生成一个language_lables文件夹,该文件夹下就是复杂驾驶场景的语言标签
python /media/kemove/8T/ll/2/scripts/generate_language_labels.py
```

## 2. 关于LiDAR BEV标签生成
```bash
conda activate simlingo

python /media/kemove/8T/ll/2/scripts/generate_lidar_bev.py
# 备注:
#  如果原simlingo环境缺少 LAZ 点云读取依赖，则执行：python -m pip install "laspy[lazrs]"
```

# 二、预训练 Scene Encoder

## 1. 关于收集到的训练和验证数据集的分析

```bash
cd /media/kemove/8T/ll/2/scripts/

conda activate simlingo

# 主要是为了确定预训练 Scene Encoder 的时候的阈值的确认
# 会生成结果文件,结果文件存放于 /media/kemove/8T/ll/2/outputs/mine_distribution
python /media/kemove/8T/ll/2/scripts/analyze_mine_distribution.py
```

## 2. 关于 Scene Encoder 的 "预训练+消融验证" 
```bash
conda acntivate simlingo

# 训练（大概需要8h训练20轮）
python /media/kemove/8T/ll/2/simlingo_mine/scene_encoder/train_scene_encoder.py

# 验证(消融实验)
# 会生成结果文件,结果文件存放于 /media/kemove/8T/ll/2/outputs/scene_encoder
python /media/kemove/8T/ll/2/simlingo_mine/scene_encoder/evaluate_scene_encoder.py
```