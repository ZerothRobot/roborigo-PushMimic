# PushMimic

[Paper](https://arxiv.org/abs/2611.30077) · [Official project and demos](https://silvery107.github.io/pushmimic/) · [中文](README.zh-CN.md)

This is a **third-party reproduction and extension** of [*PushMimic: Learning Adaptive Humanoid Box Pushing via Dynamic Motion Augmentation and Reference Distillation*](https://arxiv.org/abs/2611.30077) by Yulun Zhuang, Hanyu Zhang, Jingyu Liu, and Yanran Ding (University of Michigan).

How does a Unitree G1 push a box uphill without receiving the box mass or slope angle as policy inputs? We reconstruct a single pushing motion, optimize it for 176 mass and slope combinations, and train one policy to track those motions. Our additional experiments test how much the starting posture matters and whether mixing two types of training resets helps.

![MuJoCo simulation of a Unitree G1 pushing a 15 kg box up a 15° ramp](docs/assets/g1-push.gif)

## [机载双目视觉实验](docs/g1-vision.md)

本分支在特征级仿真中通过箱面标记的双目角点估计箱体状态。演示和下表来自 `g1-reproduction-v1` 理想状态反馈基准。随附的 `examples/g1/mixed.pt` 仅适用于该基准。

在 Linux x86-64 环境安装 uv 后执行 `bash setup.sh` 校验资源并运行 CPU 测试。然后依照[参考轨迹生成与验收](docs/g1.md)准备完整的 `runs/accepted`，在 CUDA 环境执行以下命令。

```bash
bash train-vision.sh runs/accepted runs/vision0 cuda:1
```

蒸馏和混合重置训练分别保存在 `runs/vision0/distill` 与 `runs/vision0/mixed`。每个阶段自动执行固定工况和切换工况评估。

## What changed with mixed resets?

During additional training, each reset uses either the nominal state or the condition-specific state at the same phase, each with 50% probability. The reward still tracks the condition-specific motion.

| Policy | Same starting state | Condition-specific starting state |
|---|---:|---:|
| Baseline | 525/528 | 524/528 |
| Reference distillation | 291/528 | 528/528 |
| Distillation with mixed resets | 528/528 | 528/528 |

Each column covers three seeds on the fixed training grid. Condition-specific initialization uses the true mass and slope to select a starting state. When mass or slope changed halfway through a push, the mixed-reset policy succeeded in 2 of 6 trials from the same starting state.

The paper reports a gain from 57.8% to 88.8%. Our baseline already reached 99.43% with a common start, so we could not reproduce that gain. We reconstructed the motion with inverse kinematics and the passive hand plates from the paper. Training uses mjlab and MuJoCo Warp in place of Isaac Lab. All results here are from simulation.

[Per-seed results](docs/results/sensitivity.csv) · [Experiment report (Chinese)](docs/results.md) · [Training and rendering instructions (Chinese)](docs/g1.md)

Training requires a CUDA GPU and generated references. The repository includes one inference checkpoint and its [nominal trajectory](examples/g1/nominal.npy). Full training runs and generated videos stay under `runs/`.
