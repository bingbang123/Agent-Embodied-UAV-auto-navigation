<div align="center">

# 无人机如何知道该在哪里停下？

**Agent-Embodied-UAV-auto-navigation**

[GitHub · bingbang123](https://github.com/bingbang123/Agent-Embodied-UAV-auto-navigation) · [学生策略](vla_nav/model.py) · [仿真环境](airsim_rl/gym_airsim/envs/AirGym.py) · [评估代码](evaluation/runner.py)

<img src="picture/aerovla_japanese_street.png" width="512" alt="AirSim 机载相机视角，街道两侧是建筑，前方有一辆面包车">

*AirSim · Japanese_Street · 无人机前视相机*

</div>

> “飞向右前方约 62 米处，避开障碍，到达后悬停。”

这条指令给出了方向和距离，却没有告诉无人机什么时候转向、从哪里绕过障碍，或者眼前的画面是否意味着已经到达。每次执行动作后，无人机都会收到新的观测，再决定下一步怎么飞。

本项目用 **AirSim 仿真、强化学习和行为克隆** 研究这个过程。一个能读取目标坐标的 SAC 策略负责示范飞行。另一个视觉语言动作模型（VLA）跟着示范学习，在测试时仅凭机载观测、指令和上一步动作做决定。目标坐标留给仿真环境判分。

## 一次飞行，两种结局

假设无人机已经飞进目标区域。此时继续前进和选择悬停，可能只差一个动作，却会得到不同的评估结果。

| 学生策略的飞行过程 | 曾经到达 | 任务成功 |
| --- | :---: | :---: |
| 在目标区域内发出 `STOP` | 是 | 是 |
| 飞过目标，离开后才发出 `STOP` | 是 | 否 |
| 还没进入目标区域就发出 `STOP` | 否 | 否 |

[闭环评估器](evaluation/runner.py) 分别统计 **曾经到达的比例**（`oracle_success_rate`）和 **正确停下的比例**（`success_rate`）。两者的差值就是有效回合中曾进入目标区域、最终却没能在那里停下的比例。结合碰撞、超时和错误停止记录，可以进一步定位失败发生在哪一步。

SAC 教师进入目标区域后由环境自动结束回合。比较两种策略时，需要同时考虑它们获得的信息和停止规则。

## 从坐标导航到指令导航

```mermaid
flowchart LR
    A["目标坐标、深度图与飞行状态"] --> B["SAC 教师"]
    B --> C["飞行动作与到达标签"]
    D["机载传感器与任务指令"] --> E["示范数据集"]
    C --> E
    E -->|行为克隆| F["VLA 学生"]
    F -->|飞行动作| G["AirSim 场景"]
    G -->|下一帧观测| F
    F -->|STOP| H["检查停止位置"]
```

### 教师怎样学会飞行

[CLSA-SAC](airsim_rl/SAC.py) 从四帧前视深度图和九维导航状态中选择动作。无人机可以原地转向、以两档速度直飞或转弯，也可以升降，共有 10 种动作。训练时先开放较容易的航线，随着成功率上升，再加入更长、绕行更多的航线。

同一套地图可以用来研究两个问题。训练[跨地图共享策略](airsim_rl/gym_airsim/envs/aerovla_training.py)可以观察一个模型能否适应不同街区。用[分地图专家](airsim_rl/train_experts.py)继续微调，则可以在每张地图的固定验证航线上考察专门训练的效果。

### 连续控制的分地图教师

[连续控制训练器](airsim_rl/train_velocity.py)为每张地图单独训练一个 SAC 模型。它复用旧模型的部分编码层，由目标跟踪器根据目标方位和前方净空给出基础指令，SAC 学习修正量。[控制器](airsim_rl/velocity_nav.py)每 0.4 秒发出前进速度、向下速度和偏航角速度，单位依次为 m/s、m/s、度/s。若相机整帧深度固定为 1 米，教师改用前向激光雷达投影。采集器会把这种相机深度标为无效。

训练先用 18、40、75 米的局部目标，再逐渐开放完整航线。各阶段另有 15% 的概率使用全训练集中的完整航线。每张地图每轮约 2 万步，最多 5 轮。前四轮若前 20 条验证航线成功少于 12 条，则结束该轮筛查。最后一轮始终验证全部 100 条航线。仅成功至少 91 条才达标，碰撞优先于到达，归位失败也计入分母。另留 20 条测试航线，不用于选模型。

在本机已激活的 `llamauav` 环境中，从仓库根目录运行以下命令。第一条只读，第二条用于调度器停止后恢复。训练依赖本机 `results/experts_20261221` 的计划、对应预训练权重、显示器 `:100` 和脚本指定的 GPU。

```bash
bash airsim_rl/scripts/status.sh
(cd airsim_rl && python -u train_velocity.py)
```

每张地图的目录位于 `airsim_rl/results/velocity_experts/<地图名>/`。约每 2000 步结束一个回合后写入 `resume.pt` 和 `latest.pt`。选用 `best.pt` 前请查看 `best.json` 中的 `attempts` 和 `passed`，避免把筛查成绩当成完整验证结果。采集和评估入口的 `--teacher` 支持这些权重。连续示范的 `dataset_version` 为 2，动作保存为三个物理量，停止帧仍用 `STOP`。下文的离散 VLA 分类训练只支持版本 1。

### 学生从示范中看到了什么

[采集器](collection/runner.py) 在执行动作之前记录观测，把当时的画面与教师接下来选择的动作配成训练样本。成功轨迹末尾再记录一帧，标记为 `STOP`。这最后一帧为学生提供了学习停止时机的样本。

| 输入 | 模型如何使用 |
| --- | --- |
| 语言指令 | 默认由 GRU 编码，也可用本地 CLIP 的文本编码器 |
| RGB 与深度图 | 分别提取外观和距离特征 |
| LiDAR | 将点云投影到 32 × 128 的距离图 |
| 模拟红外 | 可选输入，使用 AirSim 对象 ID 灰度值，无法代表实际温度 |
| 上一步动作 | 将上一条飞行指令编码后送入决策层 |

[学生模型](vla_nav/model.py) 默认使用 RGB、深度和 LiDAR。它根据指令、各传感器的特征和采样时间差计算权重，屏蔽缺失的观测，最后在 10 个飞行动作和 `STOP` 之间做选择。使用本地 CLIP 时，图像和文本编码器保持冻结。

## 如何判断模型是否用到了指令？

挑选一组**地图、起点和初始朝向相同，目标不同**的任务。先让模型按原指令各飞一次，再交换组内指令，保持评分目标不变。这样可以观察，面对相同的初始画面，模型是否会随指令改变路线。

| 实验 | 改动 | 重点观察 |
| --- | --- | --- |
| 交换指令 | 评估时加 `--language shuffled` | 航线和成功率是否随指令改变 |
| 隐去距离信息 | 评估时加 `--drop-modalities depth lidar` | 碰撞率与终点误差 |
| 降低画面亮度 | 评估时加 `--rgb-gain 0.3` | 不同地图上的成功率变化 |
| 比较融合方式 | 重新训练时加 `--fusion concat` | 同一测试集上的成功率与决策延迟 |

以上是可运行的实验设计。实际指标由每次评估生成的 `summary.json` 给出。

## 动手复现

下面的命令以 Linux 和 Bash 为例，均从仓库根目录执行。已有示范数据可直接从第 4 步开始，离线训练无需启动 AirSim。

```bash
git clone https://github.com/bingbang123/Agent-Embodied-UAV-auto-navigation.git
cd Agent-Embodied-UAV-auto-navigation
```

<details>
<summary><strong>1 · 准备 Python 环境和 TravelUAV 地图</strong></summary>

以下版本取自本地开发环境。安装 PyTorch 时按机器的 CUDA 环境选择对应版本。

```bash
conda create -n llamauav python=3.10 -y
conda activate llamauav
python -m pip install torch==2.0.1 numpy==1.26.3 opencv-python==4.10.0.84
python -m pip install gym==0.26.2 tensorboardX==2.6.5 psutil tqdm msgpack-rpc-python
python -m pip install airsim==1.8.1
python -m vla_nav --help
```

使用本地 CLIP 时另装 `transformers`，开发环境使用 `4.31.0`。

**仿真资源需另行准备。** 仓库中的 [AirSim/](AirSim/) 是源码。默认流程使用已编译的 TravelUAV 场景、AirSim 配置、地图注册表和 AeroVLA 航线。

在 [machine_dependent_settings.py](airsim_rl/settings_folder/machine_dependent_settings.py) 中将 `aerovla_registry` 改为本地 `registry.json` 的绝对路径。核对注册表 `maps` 下的 `launcher`、`settings`、`config`、`routes_train` 和 `routes_all`。加载逻辑见 [aerovla_scene.py](airsim_rl/gym_airsim/envs/aerovla_scene.py)。

</details>

<details>
<summary><strong>2 · 训练 SAC 教师，或使用已有权重跳过此步</strong></summary>

选择至少两张已注册的地图。第一条命令只检查课程配置，第二条命令自动启动场景并训练共享策略。

```bash
(cd airsim_rl && python SAC.py --scenes Japanese_Street ModularPark London_Street --scene-plan)

(cd airsim_rl && python SAC.py --scenes Japanese_Street ModularPark London_Street \
  --scene-episodes 10 --scene-port 41552 --device cuda:0)
```

多地图课程依次开放 25%、50%、100% 的训练航线。各地图在当前阶段至少完成 30 回合后，按地图等权平均成功率判断是否升阶，两次阈值为 60% 和 70%。

只使用一张地图时，先在本机配置中设置 `aerovla_scene`，并把 [start_scene.sh](airsim_rl/scripts/start_scene.sh) 的 `MANAGER` 指向外部工具 `AirSim_Data/tools/scene_manager.py`。在一个终端启动场景，在另一个已激活环境的终端运行训练命令。

```bash
PY="$(command -v python)" SCENE=Japanese_Street bash airsim_rl/scripts/start_scene.sh
```

```bash
(cd airsim_rl && python SAC.py --total_steps 200000 --replay_size 20000)
```

权重位于 `airsim_rl/results/AirSimEnv-v42/SAC/run*/models/`。分地图专家脚本依赖已有实验的课程文件、权重和 GPU 映射，使用前需按本机修改 `prepare()` 和设备配置。

</details>

<details>
<summary><strong>3 · 定义任务并采集示范</strong></summary>

将以下内容保存为 `tasks.json`。这三条本地航线用于检查流程，指令根据起终点和初始朝向估算。正式训练需扩充数据。上面的指令交换实验还需补充同起点、同朝向的不同目标任务。

```json
[
  {
    "id": "street_train_01", "scene": "Japanese_Street", "route": "0130a196",
    "instruction": "飞向后方约 29 米处，避开障碍并悬停。", "split": "train"
  },
  {
    "id": "street_val_01", "scene": "Japanese_Street", "route": "f2f270f4",
    "instruction": "飞向右前方约 62 米处，避开障碍，到达后悬停。", "split": "val"
  },
  {
    "id": "street_test_01", "scene": "Japanese_Street", "route": "9cacf34a",
    "instruction": "飞向左前方约 64 米处，抵达后悬停。", "split": "test"
  }
]
```

也可以用 `start`、`goal` 和 `yaw_rad` 替换 `route`。坐标采用 AirSim NED，单位为米，z 轴向下为正。相同或反向的起终点对必须位于同一数据划分。用相同的 `group` 标记覆盖同一路段的任务。

将 `TEACHER` 改为实际生成的可信权重路径。每次运行选择新的输出目录。

```bash
python -m vla_nav check-tasks --tasks tasks.json
TEACHER=airsim_rl/results/AirSimEnv-v42/SAC/run1/models/actor_model_199999.pt
python -m vla_nav collect --tasks tasks.json --teacher "$TEACHER" --out results/vla/demos
```

检查 `rollouts.jsonl`，确认训练集和验证集均有成功示范。采集器默认只保存成功轨迹的观测帧，测试集留给闭环评估。

</details>

<details>
<summary><strong>4 · 训练学生并在测试航线上飞行</strong></summary>

```bash
python -m vla_nav train --dataset results/vla/demos \
  --out results/vla/student --modalities rgb depth lidar --epochs 15 --balance-actions

python -m vla_nav evaluate --tasks tasks.json --split test \
  --model results/vla/student/best.pt --out results/vla/test_student
```

[训练程序](training/runner.py) 按验证集动作分类的平衡准确率选择 `best.pt`。要查看无人机实际飞到了哪里，请检查闭环评估结果中的最近距离 `best_distance_m`、终点距离 `final_distance_m` 和结束原因 `outcome`。

同一组任务也可以交给教师执行。以下命令使用第 3 步设置的 `TEACHER`。

```bash
python -m vla_nav evaluate --tasks tasks.json --split test \
  --teacher "$TEACHER" --out results/vla/test_teacher
```

采集和评估默认使用端口 `41553`。多 GPU 机器可用 `--scene-gpu` 设置 Unreal 的 Vulkan 适配器，用 `--device` 设置 PyTorch 设备，两者编号可能不同。

</details>

---

[项目仓库](https://github.com/bingbang123/Agent-Embodied-UAV-auto-navigation) · [任务格式](vla_nav/tasks.py) · [传感器接口](vla_nav/sensors.py) · [全部命令](vla_nav/__main__.py) · [早期场景参考 AirLearning](https://github.com/harvard-edge/AirLearning)
