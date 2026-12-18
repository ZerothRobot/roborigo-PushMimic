# G1 动态交互实验

A1 使用 runs/mocap0/mixed/latest.pt，保持原始网格、基础参考起点和轻度动捕误差。验收统计终点误差不超过 0.1 米、无跌倒且无禁止接触的交集。

A2 在单个回合内改变箱体惯性、箱体接触摩擦及等效重力方向。保留固定工况，混合随机变化和第 225 帧突卸。切换后使用新工况对应的跟踪目标。摩擦变化同时影响手箱接触与箱地接触。

A3 通过快速运动反馈和慢速历史特征扩展策略。新输入权重初始化为零。策略仅访问模拟测量和基础参考，工况、质心和接触状态用于训练评价。

A4 对部分箱体施加短时前向力，鼓励双手重新接触。用质心速度估算捕获点，以低位踝关节近似支撑足，奖励落脚位置接近捕获点。

A5 独立使用竖直重力和倾斜几何地面，在坡面坐标系比较轨迹。多种子结果分开保存。固定几何坡面和瞬时等效坡度切换分别报告。

## 复现实验

在当前工作树准备完整的 176 组参考与动捕基准权重。三个种子共用同一基准权重。历史特征包含运动量与快速滤波值之差，以及相对箱位、箱速和手臂关节偏差的慢速指数滑动平均。当前在同一次微调中联合训练 A2 至 A4，未做逐项消融。

```bash
source env.sh
for seed in 0 1 2; do
    out=runs/dynamic/seed$seed
    python -m pushmimic.g1.train runs/accepted "$out" --dynamic --mode distill --initial runs/mocap0/mixed/latest.pt --nominal-reset 0.5 --device cuda:0 --seed "$seed" --iterations 2400
    for kind in switches grid ramp friction; do
        arg="--$kind"
        if [[ $kind == grid ]]; then arg=""; fi
        python -m pushmimic.g1.evaluate runs/accepted "$out/latest.pt" $arg --output "$out/$kind.csv" --sensor-seed 0
    done
done
```

摩擦测试从 15 kg、15° 和摩擦系数 0.5 开始，4.5 秒后分别切换至 0.32 和 0.68。几何坡道为固定坡度长方体，记录的状态已转回坡面系。该测试未包含平地进入坡面的过渡。以 CSV 中 valid_success 为准。
