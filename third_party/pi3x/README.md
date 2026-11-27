# Pi3X runtime

This directory vendors the minimal Python runtime from Pi3X. 4K4World loads it
through `4k4World/datasets/frustumGS/thirdparty/pi3x_depth_provider.py`.

The checkpoint is intentionally kept outside Git at:

```text
third_party/weights/pi3x/pi3x_model.safetensors
```

Formal inference can select this provider with:

```bash
python infer.py --input /path/to/images --output outputs/example --depth-model pi3x
```

Pi3X predicts on a patch-aligned grid. The provider bilinearly restores depth
and confidence to the Dataset working resolution before point unprojection.
