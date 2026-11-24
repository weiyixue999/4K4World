"""Detached, mask-consistent before/after rendering diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _panel(tensor, width, height):
    values = tensor.detach().float().clamp(0, 1).permute(1, 2, 0)
    array = values.mul(255).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(array)


def _metrics(prediction, reference, mask, loss_engine):
    terms = loss_engine.highres_render_loss(
        prediction.detach().float() * mask,
        reference.detach().float() * mask,
        mask,
        mse_weight=1.0,
        lpips_weight=1.0,
        ssim_weight=1.0,
        return_components=True,
    )
    mse = float(terms["mse"])
    result = {
        "mse": mse,
        "psnr": -10.0 * math.log10(max(mse, 1e-12)),
        "ssim": 1.0 - float(terms["ssim"]),
        "lpips": float(terms["lpips"]),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError(f"Non-finite refinement preview metrics: {result}")
    return result


def _aggregate(rows, key):
    pixels = sum(row["mask_pixels"] for row in rows)
    weights = [row["mask_pixels"] / pixels for row in rows]
    mse = sum(weight * row[key]["mse"] for weight, row in zip(weights, rows))
    return {
        "mse": mse,
        "psnr": -10.0 * math.log10(max(mse, 1e-12)),
        **{
            metric: sum(weight * row[key][metric] for weight, row in zip(weights, rows))
            for metric in ("ssim", "lpips")
        },
    }


@torch.no_grad()
def save_error_refiner_preview(
    output_dir,
    iteration,
    views,
    *,
    loss_engine,
    scene_path,
    thumbnail_side=480,
    error_scale=1.0,
):
    """Metrics and saved panels both retain the original render resolution.

    Both models use identical target cameras and final dataset masks. Refined
    images are detached from the real training forward pass; diagnostics do
    not change losses, train/eval modes, optimizer state, or RNG state.
    """
    prepared, rows = [], []
    for view in views:
        after = view["after"].detach().float().clamp(0, 1)
        before = view["before"].detach().float().clamp(0, 1)
        reference = loss_engine.prepare_highres_reference(view["reference"], after).detach().float()
        mask = view["mask"]
        if mask is None:
            mask = torch.ones_like(after[:1], dtype=torch.bool)
        else:
            mask = mask.detach() > 0.5
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
        if before.shape != after.shape or reference.shape != after.shape:
            raise RuntimeError("Preview requires identical GT/before/after shapes")
        if mask.shape != after[:1].shape:
            raise RuntimeError("Preview mask must match original render resolution")
        pixels = int(mask.sum())
        if pixels == 0:
            continue
        rows.append(
            {
                "view_index": int(view["view_index"]),
                "image_hw": list(after.shape[-2:]),
                "mask_pixels": pixels,
                "mask_coverage": pixels / (after.shape[-2] * after.shape[-1]),
                "before": _metrics(before, reference, mask, loss_engine),
                "after": _metrics(after, reference, mask, loss_engine),
            }
        )
        prepared.append((reference, before, after, mask))
    if not rows:
        raise RuntimeError("No valid pixels in refinement preview")
    before_metrics, after_metrics = (
        _aggregate(rows, "before"),
        _aggregate(rows, "after"),
    )
    summary = {
        **{f"before_{m}": before_metrics[m] for m in ("psnr", "ssim", "lpips")},
        **{f"after_{m}": after_metrics[m] for m in ("psnr", "ssim", "lpips")},
        **{f"delta_{m}": after_metrics[m] - before_metrics[m] for m in ("psnr", "ssim", "lpips")},
    }
    height, width = prepared[0][0].shape[-2:]
    panel_w, panel_h = width, height
    destination = Path(output_dir) / "refinement_previews"
    destination.mkdir(parents=True, exist_ok=True)
    # 预览图体积很大，只维护最新一份，避免每个周期累计占用磁盘。
    individual = destination / "latest_views"
    individual.mkdir(exist_ok=True)
    header_h, title_h, columns = 72, 112, 3
    block_h = 2 * (panel_h + header_h)
    image = Image.new(
        "RGB",
        (panel_w * columns, title_h + len(rows) * block_h),
        (22, 22, 22),
    )
    draw = ImageDraw.Draw(image)
    font = _font(18)
    draw.text(
        (8, 5),
        f"Iteration {iteration} (post-update preview) | {Path(scene_path).name}",
        font=font,
        fill="white",
    )
    draw.text(
        (8, 31),
        "Same target cameras and masks | valid-pixel-weighted aggregate",
        font=font,
        fill="white",
    )
    draw.text(
        (8, 57),
        f"PSNR {summary['before_psnr']:.4f} -> {summary['after_psnr']:.4f} dB  ({summary['delta_psnr']:+.4f}) | "
        f"SSIM {summary['before_ssim']:.5f} -> {summary['after_ssim']:.5f}  ({summary['delta_ssim']:+.5f})",
        font=font,
        fill="white",
    )
    draw.text(
        (8, 83),
        f"LPIPS {summary['before_lpips']:.5f} -> {summary['after_lpips']:.5f}  ({summary['delta_lpips']:+.5f}) | raw error display",
        font=font,
        fill="white",
    )
    for row_index, (row, tensors) in enumerate(zip(rows, prepared)):
        reference, before, after, mask = tensors
        panels = [
            reference * mask,
            before * mask,
            after * mask,
            (before - reference).abs() * mask * error_scale,
            (after - reference).abs() * mask * error_scale,
            (after - before).abs() * mask * error_scale,
        ]
        labels = [
            f"GT | target view {row['view_index']} | valid {row['mask_coverage']:.1%}",
            "BEFORE | frozen Network A",
            "AFTER | error-refined Gaussian",
            "Absolute error BEFORE",
            "Absolute error AFTER",
            "Absolute change AFTER-BEFORE",
        ]
        # 使用稳定的槽位名覆盖写入；view_index 仍记录在汇总 JSON 中。
        view_prefix = individual / f"view_slot{row_index:03d}"
        for name, tensor in zip(
            ("gt", "before", "after", "error_before", "error_after", "change"), panels
        ):
            _panel(tensor, width, height).save(str(view_prefix) + f"_{name}.png")
        mask_array = mask[0].to(torch.uint8).mul(255).cpu().numpy()
        Image.fromarray(mask_array).save(str(view_prefix) + "_mask.png")
        block_y = title_h + row_index * block_h
        for column, (panel, label) in enumerate(zip(panels, labels)):
            grid_row, grid_column = divmod(column, columns)
            x = grid_column * panel_w
            y = block_y + grid_row * (panel_h + header_h)
            draw.text((x + 6, y + 4), label, font=font, fill="white")
            if column in (1, 2):
                metric = row["before" if column == 1 else "after"]
                draw.text(
                    (x + 6, y + 29),
                    f"PSNR {metric['psnr']:.3f} dB | SSIM {metric['ssim']:.5f} | LPIPS {metric['lpips']:.5f}",
                    font=font,
                    fill="white",
                )
                if column == 2:
                    draw.text(
                        (x + 6, y + 53),
                        f"Delta: PSNR {metric['psnr'] - row['before']['psnr']:+.3f} | "
                        f"SSIM {metric['ssim'] - row['before']['ssim']:+.5f} | "
                        f"LPIPS {metric['lpips'] - row['before']['lpips']:+.5f}",
                        font=font,
                        fill="white",
                    )
            image.paste(_panel(panel, panel_w, panel_h), (x, y + header_h))
    image_path = destination / "latest.png"
    temporary = image_path.with_suffix(".tmp.png")
    image.save(temporary)
    temporary.replace(image_path)
    result = {
        "iteration": int(iteration),
        "weights_state": "after optimizer update for this iteration",
        "scene_path": scene_path,
        "image_path": str(image_path),
        "metrics_resolution": "original render resolution",
        "saved_panel_hw": [height, width],
        "individual_images_dir": str(individual),
        "metric_mask_policy": "GT and prediction both multiplied by identical binary mask; MSE divides by valid pixels times channels; SSIM/LPIPS on masked images",
        "mask_policy": "identical dataset masks for before and after; no extra erosion or crop",
        "aggregation": "valid-mask-pixel-weighted views; PSNR from weighted MSE",
        "error_display_scale": error_scale,
        "views": rows,
        "summary": summary,
    }
    metadata_path = destination / "latest.json"
    metadata_tmp = destination / "latest.tmp.json"
    metadata_tmp.write_text(json.dumps(result, indent=2) + "\n")
    metadata_tmp.replace(metadata_path)
    with (destination / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(result) + "\n")
    return result
