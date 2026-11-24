# Release 命名与兼容性检查

## 当前目录和公开名称

- `trellis2/trainers/frustum/`：960P base、2K lift、4K lift、4K error 四个独立 trainer，以及共享的采样、loss、检查和预览工具。
- `trellis2/models/sparse_backbone/sparse_unet.py`：稀疏网络 block、`SparseUNetEncoder`、`SparseUNetDecoder`。
- `trellis2/models/sparse_backbone/frustum_gaussian.py`：`FrustumGaussianEncoder`、`FrustumGaussianDecoder`。
- `trellis2/models/sparse_backbone/frustum_gaussian_skip.py`：`FrustumGaussianSkipEncoder`、`FrustumGaussianSkipDecoder`。

模型注册表、trainer 注册表、五份配置、环境检查脚本、验证脚本和 README 的路径引用同步更新，不保留旧名称的兼容别名。

## 此次改动边界

只改 Python 模块/类的名称、引用和说明，不修改网络层、forward 计算、参数键或发布权重。训练阶段划分和冻结策略保持不变。所有 17 个 checkpoint 的 SHA256 应与原发布清单一致。

本地 `validation/` 中保存历史实验记录及原研究代码的来源清单；这些内容不属于发布源码包。历史记录不进行破坏性改写。

## 检查方式

1. 检查发布文件路径、Python 的 class/function/argument 名称以及配置/导入引用。
2. 导入四个 trainer 和所有公开模型；编译检查、未定义变量检查。
3. 严格加载现有 checkpoint，对真实五视图 batch 进行完整 4K 推理，并与改名前的输出比较。
4. 对四个训练阶段分别执行真实 batch 的单步优化，检查当前阶段梯度和前置模型冻结边界。
5. 核对权重哈希及原项目源码完整性，重新生成源码包后再次检查包内命名。

测试输出位于本地 `validation/naming_audit/`，不随源码发布。此处的单步训练不等于完整收敛训练或所有阶段的多卡验证。

## 环境依赖注意项

恢复原 960P trainer 后，其 `trellis2/renderers/gaussian_render.py` 需要额外编译 `diff_gaussian_rasterization`。当前验证机器已经安装，因此960P单步测试可通过；`environment/install_4k_environment.sh` 只安装2K/4K路径所需的扩展，不构成新机器960P训练环境的完整安装流程。对外发布前需要补齐这一扩展的安装说明及许可证审查。2K/4K及error路径使用gsplat，不依赖该扩展。
