# 推理配置

`configs/4k.json` 只保留四部分：

| 部分 | 职责 |
|---|---|
| `models` | 网络结构、通道数、精度和分块大小 |
| `dataset.args` | 图像裁剪/缩放、深度处理和输入mask处理 |
| `checkpoints` | 17个模块的权重路径；相对于仓库根目录 |
| `pipeline` | 视锥体几何、点聚合、Gaussian参数组合和误差迭代 |

权重路径只在 `checkpoints` 中维护。DINO构造时需要的本地权重路径由runtime从该表派生，避免再写一份。

`scene_scale_ratio` 由 `pipeline.first_level_scale` 派生，防止dataset和视锥体尺度配置不一致。

深度来源由 `--depth-model` 指定（默认ReSplat），对应的dataset适配参数和ReSplat多视图特征开关由入口统一设置，不在JSON中重复维护。

迭代次数使用 `pipeline.refinement_iterations`，默认为 2；只有显式传入 `--iterations` 才覆盖JSON。

本轮移除52个字段项：包括不被读取的dataset名称、固定协议忽略的dataset类型、运行时派生/覆盖的参数，以及不影响完整权重推理的checkpoint和初始化选项。对应的旧 `allow_missing_checkpoint` 标记及未读取的加载状态属性也已清除。

不是所有默认值都需要删除：图像尺寸、精度、通道、分块、几何和scale范围仍显式保留，方便调整。模型参数在加载后统一冻结并进入eval模式。

Pipeline不再吞掉未知的公共几何配置，写错字段会抛出 `TypeError`，而不是被静默忽略。
