# PushMimic

> [模拟动捕训练与评估](docs/g1-mocap.md) · 本分支默认启用轻度动捕扰动。下方表格与 GIF 来自原始基准，随附权重用于零样本复测。

[原论文](https://arxiv.org/abs/2611.30077) · [官方项目与演示](https://silvery107.github.io/pushmimic/) · [English](README.md)

本项目是密歇根大学 Yulun Zhuang、Hanyu Zhang、Jingyu Liu 和 Yanran Ding 所著论文 [*PushMimic: Learning Adaptive Humanoid Box Pushing via Dynamic Motion Augmentation and Reference Distillation*](https://arxiv.org/abs/2611.30077) 的**第三方复现与改进实验**。

如果策略无法直接读取箱体质量和坡度，Unitree G1 能否自行调整姿态，把箱子推上坡？我们从一条推箱动作出发，为 176 种质量和坡度组合优化参考轨迹，训练同一个策略完成推箱。补充实验考察初始姿态对成功率的影响，并测试混合重置训练。

![MuJoCo 仿真中的 Unitree G1 沿 15° 斜坡推动 15 kg 箱体](docs/assets/g1-push.gif)

## 在 CPU 上运行一次推箱

使用 Linux x86-64、Bash 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在仓库根目录执行以下命令。

```bash
bash setup.sh
```

首次安装需要联网，完整训练依赖占用数 GB 磁盘空间。脚本在 `.venv` 创建 Python 3.12 环境，安装锁定依赖，将 [Unitree G1 模型](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) 下载到 `.assets/g1` 并[校验文件](configs/g1.sha256)。随后在无窗口 MuJoCo 中运行[随附的混合重置策略](examples/g1/mixed.pt)。无需 GPU 或自行训练。

预期输出为 **Evaluation: 1/1**。G1 在 15° 坡面上推动 15 kg 箱体，目标为 9 秒推进 3 m。验收要求终点位置误差不超过 10 cm、全程无跌倒且无非法部位接触箱体。指标和物理状态分别写入 `runs/demo/push.csv` 和 `runs/demo/push.npz`。

已有兼容模型时，可在运行脚本前将环境变量 `G1_XML` 设为 `g1_23dof.xml` 的绝对路径，并在后续命令中保留该变量。XML 同级目录需包含 `meshes/`。

## 评估随附策略

```bash
source env.sh
python -m unittest discover -s tests -v
python -m pushmimic.g1.evaluate examples/g1 examples/g1/mixed.pt --output runs/demo/grid.csv
```

随附权重来自种子 0，完成了 10000 次蒸馏训练和 2400 次混合重置训练。质量为 5 至 15 kg，间隔 1 kg，坡度为 0 至 15°，间隔 1°。单独测试 10 kg、5° 时，在评估命令中追加 `--case 10 5` 并另设输出文件名。

## 混合重置的效果

追加训练时，每次重置以相同概率选择同相位的基础参考或增强参考。奖励始终使用当前工况的增强参考。

| 策略 | 统一起姿 | 按工况起姿 |
|---|---:|---:|
| 基线 | 525/528 | 524/528 |
| 参考蒸馏 | 291/528 | 528/528 |
| 参考蒸馏与混合重置 | 528/528 | 528/528 |

每列覆盖三个种子和训练网格内的全部固定工况。按工况起姿需要在初始化时根据真实质量和坡度选择状态。统一起姿后，在推箱途中改变质量或坡度，混合重置策略成功 2/6 次。

论文报告的成功率由 57.8% 提升至 88.8%。本地统一起姿基线已达 99.43%，未复现该增幅。基础动作由逆运动学生成，被动平板手依据论文重建。训练采用 mjlab 和 MuJoCo Warp，论文使用 Isaac Lab。以上结果均来自仿真。

[各种子数据](docs/results/sensitivity.csv) · [实验报告](docs/results.md) · [训练与渲染](docs/g1.md)

训练需要 CUDA GPU 和生成的参考轨迹。仓库随附一份推理权重及其[基础轨迹](examples/g1/nominal.npy)。完整训练产物和视频保存在本地 `runs/`。
