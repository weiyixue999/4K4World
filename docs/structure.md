# Infer-only 代码职责

本仓库的发布接口为 infer-only，不通过 trainer 执行前向。旧 `trellis2/` 训练代码保留在本地并由 `.gitignore` 排除，发布的 Python 包为 `fourk4world`。

| 路径 | 职责 |
|---|---|
| `infer.py` | 命令行、遍历场景、保存图片/PLY/视频 |
| `runtime.py` | 解析配置、严格加载模型权重、创建 pipeline |
| `configs/4k.json` | 模型结构、权重、固定视图输入和前向参数；不含 optimizer 或训练配置 |
| `fourk4world/datasets/` | 读取 manifest 指定的 context；同步裁剪、内参变化、多分辨率 RGB、在线深度及点云 |
| `fourk4world/datasets/frustumGS/thirdparty/` | ReSplat、posed-PI3X、posed-DA3 深度适配 |
| `fourk4world/pipeline/frustum/reconstruction.py` | 独立 `ReconstructionPipeline`：960P → 2K → 4K → error refinement |
| `fourk4world/pipeline/frustum/observations.py` | 图像 feature backend、depth-point采样与 point→voxel 对应关系 |
| `fourk4world/pipeline/camera_utils.py` | 相机参数、spiral轨迹 |
| `fourk4world/models/` | 图像 backbone、特征融合、稀疏网络和 error refiner |
| `fourk4world/modules/` | 稀疏 tensor 与底层算子 |
| `fourk4world/representations/` | frustum几何、高斯参数组合、协方差与PLY |
| `fourk4world/utils/` | batch搬运、collate分组、视频插帧 |
| `third_party/` | vendored依赖与独立深度模型代码 |

没有训练数据的发现/选帧策略，因此没有 `ml-sharp-*` 模式。context及base由manifest明确指定；target图片不会读取，不参与深度推理或重建。

全部神经网络参数被冻结。误差归因内部仍需要 `torch.enable_grad()`：它求光栅化颜色探针的导数来汇总误差信号，不更新网络权重，不能简单替换成全局 `torch.inference_mode()`。

权重保留在 `weights/` 和 `third_party/weights/`，不纳入 Git。迁移机器时需要携带实际权重内容。

本地训练仍可通过 `train.py` 使用，读取独立保留的 `training_runtime.py` 和 `configs/train_*.json`；默认配置备份为 `configs/local_training_4k.json`。这些训练文件均不发布。
