# 推理输入

只有图片而没有相机参数时，先按 [预处理说明](preprocess.md) 使用 `preprocess.py` 估计pose和内参；输出即为下面的格式。

```text
scene/
  context/
    frame_00010.png
    frame_00030.png
    frame_00050.png
  evaluation_manifest.json
```

不需要 target、target mask、images_2 或 images_4。输入原始高分辨率图片；dataset自行生成三个对齐的分辨率层级。

manifest中的每张context图片都必须有原生图片尺寸、内参和camera-to-world位姿。下面仅展示一条frame记录的格式，实际需要提供所有context记录，且至少两个不同相机：

```json
{
  "base_frame": "context/frame_00030.png",
  "frames": {
    "context/frame_00030.png": {
      "width": 3840,
      "height": 2160,
      "intrinsics": {"fx": 2500, "fy": 2500, "cx": 1920, "cy": 1080},
      "c2w": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
      "camera_model": "OPENCV",
      "distortion": {"k1":0,"k2":0,"p1":0,"p2":0,"parameters":[]}
    }
  }
}
```

这里的 `c2w` 使用原benchmark的 **OpenGL相机轴约定**；读取时右乘 `diag(1,-1,-1,1)` 一次转换为OpenCV相机轴。不要把OpenCV c2w未经转换直接写进去。`camera_model`字段不改变该pose约定。

`width/height` 和内参必须对应存盘图片的原始画布。dataset先按1.875:1中心裁剪，同步平移主点，再等比例缩放到3840×2048；由此下采样得到1920×1024和960×512，并同步缩放内参。不拉伸图片。

ReSplat / posed-PI3X / posed-DA3均使用context RGB和给定相机。PI3X、DA3的深度适配器会将输出处理到960×512。ReSplat还提供128维多视图特征；切换到PI3X或DA3时自动关闭该特征残差。
