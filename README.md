# PushMimic · RoboRigo

本仓库按 [PushMimic 论文](https://arxiv.org/html/2611.30077v1) 独立实现 RoboRigo 的仿真研究框架。当前可检查场景与算法接口，尚无正式推箱动作、增强数据集、训练权重或性能结论。详见[设计文档](docs/design.md)和[原作者项目页](https://silvery107.github.io/pushmimic/)。

## 本地检查

```bash
cd /data/PushMimic
source env.sh
python -m unittest discover -s tests -v
```

检查只在 CPU 上运行，包含 12 组场景构建、固定姿态短时积分、两条候选轨迹的代价计算和无梯度前向计算。不会调用轨迹优化或更新网络参数。

默认读取 /home/zero/Zeroth-roborigo 下的 roborigo-description 与 roborigo-rl-mjlab/.venv。可在载入 env.sh 前通过 ROBORIGO_DESCRIPTION、PUSHMIMIC_VENV 指向其他本地副本。实测 Python 3.12.16、MuJoCo 3.11.0、NumPy 2.5.5、SciPy 1.18.1、PyTorch 2.15.0+cu132。机器人模型使用 assets/URDF_v0/mjcf/roborigo.xml。原始资产仅供读取。

## 论文对应关系

| 论文 | 实现 | 当前边界 |
|---|---|---|
| II-C、II-D | [sbto.py](pushmimic/sbto.py) | 关节目标节点、交叉熵采样、递增时域与简化代价。尚未运行完整优化 |
| III-A | [scene.py](pushmimic/scene.py)、[env.py](pushmimic/env.py) | 单环境接口和并行物理积分。跟踪奖励为简化形式，未标定随机扰动和权重 |
| III-B | [motion.py](pushmimic/motion.py)、[ppo.py](pushmimic/ppo.py) | 参考分配、非对称网络、GAE 与损失函数。无训练循环、优化器或权重写入 |
| IV | [evaluate.py](pushmimic/evaluate.py) | 单回合终点误差、双臂接触占比与失败标记。未开展多种子实验 |

### 参考动作格式

Motion 读写 NPZ。字段为 state、mass（kg）、slope（度）。state 每行对应一个 20 ms 控制帧，采用坡面坐标系。两类参考必须等长并从零时刻对齐。四元数顺序为 wxyz。

| 列切片 | 内容 |
|---|---|
| 0 | 时间，单位为秒 |
| 1:8 | 基座位置与四元数 |
| 8:29 | 按 MJCF 顺序排列的 21 个关节位置 |
| 29:36 | 箱体位置与四元数 |
| 36:42 | 基座线速度和角速度 |
| 42:63 | 关节速度 |
| 63:69 | 箱体线速度和角速度 |

baseline 使用基础帧重置与计算奖励。distill 需要显式传入对应工况的增强帧，工况不符时拒绝运行。两种模式的 Actor 均使用基础帧、机器人和箱体观测及上一步动作，共 132 维。Critic 另接收质量、坡度和目标帧的 68 维广义位置与速度，共 202 维。

### 本体适配

- 使用原生 MuJoCo 与 PyTorch，未接入 mjlab 任务注册或 Isaac Lab。场景通过旋转重力表达坡度，沿坡面正向推箱。箱体尺寸为 0.50 × 0.50 × 0.65 m。
- 控制周期内积分 4 次。模型按关节名称读取 PD 增益和转子惯量，保留力矩限幅。仅在内存中排除同侧膝关节连杆与踝滚转连杆的重叠碰撞。
- 双臂末端以肘关节下游连杆的碰撞几何近似，未建模论文的铰接平板手。连杆接触无法区分前臂与末端接触，后续需细分。
- [参数文件](configs/roborigo.toml) 为本机实验候选值。contact_fixture 仅提供两帧静态姿态。正式实验需要先提供重定向的基础动作和同步箱体轨迹，核对接触与足底滑移，再验证优化轨迹的可行性。
