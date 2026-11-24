# 分阶段训练

四个阶段分别启动、分别保存优化器/采样器状态。不能把完整推理链当作一个联合训练阶段。

| 阶段 | 配置 | 冻结边界 |
|---|---|---|
| 960P | `configs/train_960p.json` | DINO 默认冻结，CNN 按配置训练；训练基础稀疏 encoder/decoder 和融合模块 |
| 2K | `configs/train_2k.json` | 960P 全部冻结；训练局部 CNN、point fusion、2K sparse lift、2K head |
| 4K | `configs/train_4k.json` | 960P、2K（含图像提取器）冻结；只训练 4K point fusion、sparse lift、head |
| Error | `configs/train_error_4k.json` | 960P、2K、4K 全部冻结；只训练 error voxel refiner |

960P、2K、4K lift 沿用原项目的独立 trainer。Error trainer 保留已验证的独立 4K error 路径，只去掉兼任 lift 的开关。四个类均直接继承 `BasicTrainer`。

## 启动

```bash
NUM_GPUS=8 bash scripts/train.sh --config configs/train_960p.json --data /datasets/DL3DV_selected --output outputs/base960
NUM_GPUS=8 bash scripts/train.sh --config configs/train_2k.json --data /datasets/DL3DV_selected --output outputs/lift2k
NUM_GPUS=8 bash scripts/train.sh --config configs/train_4k.json --data /datasets/DL3DV_selected --output outputs/lift4k
NUM_GPUS=8 bash scripts/train.sh --config configs/train_error_4k.json --data /datasets/DL3DV_selected --output outputs/error4k
```

上面是四个独立任务示例，不会自动串行训练或寻找上一阶段最新权重。每一步应先确认上一阶段完成，再更新下一阶段配置的 `checkpoints`。

## 权重交接

模板默认从 release 已提供的权重启动。`checkpoints` 中的路径相对于 release 根目录，也可以写绝对路径；每个非空文件都严格加载。显式写 `null` 表示该模块重新初始化，而不是缺失权重时悄悄回退。

1. 960P 完成后，将 2K 配置中基础八个模块的路径指向 `outputs/base960/ckpts/` 下对应文件。
2. 2K 完成后，将 4K 配置中的基础八个模块和五个 2K 模块指向上述阶段的 checkpoint。
3. 4K 完成后，将 error 配置中的前置十六个模块指向训练后的 checkpoint。
4. Error 权重默认使用原始单下划线版本；可以在配置中替换。它不会参与前置生成模型的训练。

2K 原 trainer 的模块键使用 `highres_*`，4K 输入侧使用 `image_2k_*`。二者是同一组结构，配置中对接文件路径即可，不需要修改 state dict：

| 2K 输出键 | 4K / error 输入键 |
|---|---|
| `highres_local_feature` | `image_2k_local_feature` |
| `highres_context_feature` | `image_2k_context_feature` |
| `highres_point_fusion` | `image_2k_point_fusion` |
| `highres_voxel_refiner` | `image_2k_voxel_refiner` |
| `highres_gaussian_head` | `image_2k_gaussian_head` |

新阶段 head 的 checkpoint 为 `null` 时，lift trainer 按原实现从上一阶段 head 初始化；已经加载的 head 不应被初始化覆盖。Gaussian head 的学习率为该阶段主学习率的 0.25 倍。

同一阶段断点续训使用原输出目录和 `--resume-step`。跨阶段使用 checkpoint 初始化，不恢复上一阶段的 optimizer。

4K lift 和 error 的模板保留 1920×1024 随机监督裁窗（焦距不变，主点平移），以适配 48GB GPU；推理仍输出完整 3840×2048。
