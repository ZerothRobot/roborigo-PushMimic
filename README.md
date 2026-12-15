# PushMimic · G1 与 RoboRigo

主实验为 23 个驱动关节的 Unitree G1 双平板手仿真。RoboRigo 为独立适配实验。两套模型、数据格式和检查点分别管理。[本地论文](paper/2611.30077v1.pdf) · [作者项目页](https://silvery107.github.io/pushmimic/) · [复现设计](docs/design.md)

## G1 仿真实验

[三种子结果与起姿对照](docs/results.md) · [并排回放](runs/comparison.mp4) · [混合重置策略](runs/policy.mp4)

在 /data/PushMimic 下执行 `source env.sh`。主实验使用 [G1 子包](pushmimic/g1)，具体参数与完整命令见 [G1 实验说明](docs/g1.md)。本地 runs 目录保留数据与权重，未纳入 Git。

| 目录 | 内容 |
|---|---|
| runs/g1grid | 9 秒、3 米基础参考与 176 个工况的首轮优化候选 |
| runs/accepted | 逐工况筛选的合格参考、来源索引和缺失清单 |
| runs/base0、base1、base2 | 三个种子的基础参考跟踪 |
| runs/distill0、distill1、distill2 | 三个种子的增强参考蒸馏 |

## RoboRigo 本地仿真

在仓库根目录运行以下命令。虚拟环境为本项目的 `.venv`，首次创建或重建时执行 `uv sync --locked`。日常使用可直接激活已有环境。

```bash
cd /data/PushMimic
source env.sh
python -m pushmimic.sim --device cuda:1 --num-envs 2
python -m pushmimic.sim --device cuda:1 --num-envs 2 --mass 1 --slope 3
```

[仿真入口](pushmimic/sim.py) 通过 mjlab Simulation 加载同一套 MuJoCo 场景，用 MuJoCo Warp 执行两个并行环境。默认箱体质量为 0.5 kg，坡度为 0°。首轮可能等待 Warp 编译。程序检查初始双臂接触，积分 4 个物理步，验证状态有限且仿真时间达到 20 ms，输出 Simulation OK 后退出。该命令为无窗口检查，不启动训练。

## 环境和文件校验

```bash
sha256sum -c paper/SHA256SUMS
uv pip check
.venv/bin/python -m unittest discover -s tests -v
```

CPU 测试覆盖 12 组场景、固定姿态短时积分、候选轨迹代价和无梯度网络前向计算。论文版本与来源见 [paper](paper/README.md)。

| 组件 | 本机配置 |
|---|---|
| Python | 3.12.16，Linux x86_64 |
| 仿真 | mjlab 1.6.0、MuJoCo 3.11.0、MuJoCo Warp 3.11.0、Warp 1.16.0 |
| 计算 | PyTorch 2.15.0、NumPy 2.5.5、SciPy 1.18.1 |
| 本体 | [pyproject.toml](pyproject.toml) 以可编辑方式引用 /home/zero/Zeroth-roborigo/roborigo-description，使用其 assets/URDF_v0/mjcf/roborigo.xml 与执行器配置 |

依赖版本由 [uv.lock](uv.lock) 固定。mjviser 锁定到 0.0.16，保证 MuJoCo 绑定来源唯一。若更换本体仓库位置，更新 pyproject.toml 中的本地路径后执行 `uv lock && uv sync --locked`。

## RoboRigo 论文对应关系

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

- 原生 MuJoCo 负责轨迹积分和单环境接口，mjlab 负责并行场景检查。尚未注册强化学习训练任务。场景通过旋转重力表达坡度，沿坡面正向推箱。箱体尺寸为 0.50 × 0.50 × 0.65 m。
- 控制周期内积分 4 次。模型按关节名称读取 PD 增益和转子惯量，保留力矩限幅。仅在内存中排除同侧膝关节连杆与踝滚转连杆的重叠碰撞。
- 双臂末端以肘关节下游连杆的碰撞几何近似，未建模论文的铰接平板手。连杆接触无法区分前臂与末端接触，后续需细分。
- [参数文件](configs/roborigo.toml) 为本机实验候选值。contact_fixture 仅提供两帧静态姿态。正式实验需要先提供重定向的基础动作和同步箱体轨迹，核对接触与足底滑移，再验证优化轨迹的可行性。
