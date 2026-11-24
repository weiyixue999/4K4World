# 从普通图片构建推理输入

默认使用COLMAP估计相机：

```bash
python preprocess.py --images /path/to/images --output /path/to/scene
```

也可使用已有的神经几何模型权重：

```bash
python preprocess.py --images /path/to/images --output /path/to/scene --method da3
python preprocess.py --images /path/to/images --output /path/to/scene --method pi3x
```

随后直接运行：

```bash
python infer.py --input /path/to/scene --output outputs/scene
```

`preprocess.py --method` 选择相机估计器；`infer.py --depth-model` 独立选择在线深度模型，二者不绑定。预处理不需要事先提供内参或pose。

## 选帧与输出

输入文件夹中的全部图片均作为context，不自动抽取五张，也不创建target。至少需要两张有重叠、有视差的图片。支持JPG、PNG、WebP、TIFF；按文件名排序。

默认将相机光轴yaw居中的那张设为base，而不是按相机位置的轨道角度选base。也可以通过 `--base IMG_1234.JPG` 指定原始文件名。

```text
scene/
  context/
    00000_IMG_1233.png
    00001_IMG_1234.png
    ...
  evaluation_manifest.json
```

每张图片在manifest中有实际宽高、像素内参、OpenGL c2w和原始文件名。文件名加序号是为了避免不同输入后缀/文件名映射时冲突。相机在导出前统一为OpenCV c2w，再右乘 `diag(1,-1,-1,1)` 写成当前dataset所需的OpenGL约定；dataset读取时只转换一次。

输出图片保持原生尺寸，不提前裁成模型输入比例。后续dataset负责1.875:1裁剪与三分辨率构造。

## 三种相机估计

- **COLMAP（默认）**：通过pycolmap执行SIFT、全配对匹配和增量SfM；特征工作长边不超过1600，标定仍对应原图。随后导出去畸变图片及对应pinhole内参。若不是全部图片注册到同一重建，直接报告未注册图片，不静默丢帧，也不偷偷切换模型。
- **DA3**：不传入pose/K先验。输入在518长边级别、14像素对齐的共同画布上推理。将返回的w2c求逆，并把内参从模型处理画布逆变换回原生图片。
- **PI3X**：整组图片一次送入unposed模型，最长边518、14像素对齐，不分块。使用输出的camera poses，并由预测rays拟合pinhole内参，再恢复原生图片标定。

两种神经模型会记录逐图的中心裁剪/缩放矩阵，并将其逆作用于K，不将工作图内参直接误当成原图内参。它们不估计镜头畸变，输出是近似pinhole相机；强畸变输入优先用COLMAP。

COLMAP使用已安装的pycolmap（环境依赖中已固定版本）；如该安装没有CUDA，会使用CPU。DA3/PI3X默认使用CUDA和 `third_party/weights/` 中的本地权重。

输出目录必须不存在或为空。默认中间数据在临时目录处理并自动清理；加 `--work-dir /path/to/empty/work` 可保留COLMAP数据库、稀疏模型及去畸变中间结果。默认四个CPU线程，可用 `--threads` 调整。
