"""Diagnostic logging and boundary-check utilities for Frustum trainers."""

import math

import torch
import torch.distributed as dist


class LoggerAndCheck:
    """Keep diagnostic logging and validation out of the training pipeline."""

    def __init__(self, trainer):
        self.trainer = trainer

    @staticmethod
    def _is_main_process():
        return not dist.is_initialized() or dist.get_rank() == 0

    @staticmethod
    def require_finite(name, tensor):
        if not torch.is_tensor(tensor):
            return
        flat = tensor.reshape(-1)
        chunk_size = 1 << 20
        has_non_finite = False
        finite_count = 0
        for chunk in flat.split(chunk_size):
            finite = torch.isfinite(chunk)
            count = int(finite.sum().item())
            finite_count += count
            if count != chunk.numel():
                has_non_finite = True
        if not has_non_finite:
            return
        finite_min = None
        finite_max = None
        for chunk in flat.split(chunk_size):
            finite = torch.isfinite(chunk)
            if finite.any():
                values = chunk[finite].detach()
                chunk_min = values.min()
                chunk_max = values.max()
                finite_min = chunk_min if finite_min is None else torch.minimum(finite_min, chunk_min)
                finite_max = chunk_max if finite_max is None else torch.maximum(finite_max, chunk_max)
        if finite_min is None:
            min_val = max_val = float("nan")
        else:
            min_val = float(finite_min.cpu())
            max_val = float(finite_max.cpu())
        raise RuntimeError(
            f"Non-finite tensor detected in {name}: finite={finite_count}/"
            f"{tensor.numel()}, min={min_val}, max={max_val}"
        )

    @staticmethod
    def check_cnn_dino_fusion_channels(fusion_module, cnn_features, dino_features):
        expected_cnn = getattr(fusion_module, "cnn_channels", None)
        expected_dino = getattr(fusion_module, "dino_channels", None)
        if expected_cnn is not None and int(expected_cnn) != cnn_features.shape[-1]:
            raise RuntimeError(
                f"cnn_dino_fusion expects CNN C={expected_cnn}, "
                f"got {cnn_features.shape[-1]}"
            )
        if expected_dino is not None and int(expected_dino) != dino_features.shape[-1]:
            raise RuntimeError(
                f"cnn_dino_fusion expects DINO C={expected_dino}, "
                f"got {dino_features.shape[-1]}"
            )

    @torch.no_grad()
    def should_skip_for_active_voxel_limit(
        self, sparse_tensor, maximum, sample_paths=None
    ):
        """Return one DDP-consistent decision for an oversized sparse batch.

        The sparse tensor is local to each rank.  If any rank exceeds the
        limit, every rank must skip the optimizer step; letting only the
        oversized rank stop would deadlock the following DDP backward pass.
        """
        maximum = int(maximum)
        if maximum <= 0:
            return False, ()

        local_count = int(sparse_tensor.feats.shape[0])
        device = sparse_tensor.feats.device
        if dist.is_initialized():
            # NCCL collectives require CUDA tensors; CPU backends do not.
            collective_device = device if dist.get_backend() == "nccl" else "cpu"
            local = torch.tensor(
                local_count, dtype=torch.int64, device=collective_device
            )
            gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, local)
            counts = tuple(int(value.item()) for value in gathered)
        else:
            counts = (local_count,)

        should_skip = max(counts) > maximum
        if should_skip and self._is_main_process():
            print(
                "[active-voxel-limit] skip optimizer step: "
                f"counts_per_rank={counts}, limit={maximum}",
                flush=True,
            )
        if local_count > maximum:
            rank = dist.get_rank() if dist.is_initialized() else 0
            print(
                "[active-voxel-limit] oversized local batch: "
                f"rank={rank}, active_voxels={local_count}, paths={sample_paths}",
                flush=True,
            )
        return should_skip, counts

    @torch.no_grad()
    def should_skip_for_render_oom(self, local_oom, device, sample_paths=None):
        """Synchronize a render OOM into one DDP-wide batch-skip decision.

        Continuing with the successfully rendered views keeps a partial CUDA
        graph alive and usually fails again during backward.  Every rank must
        therefore discard the same batch when any one rank runs out of memory.
        """
        local_oom = bool(local_oom)
        if dist.is_initialized():
            collective_device = device if dist.get_backend() == "nccl" else "cpu"
            flag = torch.tensor(
                int(local_oom), dtype=torch.int32, device=collective_device
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            should_skip = bool(flag.item())
        else:
            should_skip = local_oom

        if local_oom:
            rank = dist.get_rank() if dist.is_initialized() else 0
            print(
                "[render-oom] local renderer OOM: "
                f"rank={rank}, paths={sample_paths}",
                flush=True,
            )
        if should_skip and self._is_main_process():
            print(
                "[render-oom] skip the complete batch on every rank",
                flush=True,
            )
        return should_skip

    @torch.no_grad()
    def should_skip_for_empty_supervision(
        self, local_empty, device, sample_paths=None
    ):
        """Skip the batch on every rank when one rank has no valid target."""
        local_empty = bool(local_empty)
        if dist.is_initialized():
            collective_device = device if dist.get_backend() == "nccl" else "cpu"
            flag = torch.tensor(
                int(local_empty), dtype=torch.int32, device=collective_device
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            should_skip = bool(flag.item())
        else:
            should_skip = local_empty

        if local_empty:
            rank = dist.get_rank() if dist.is_initialized() else 0
            print(
                "[empty-supervision] no valid target mask: "
                f"rank={rank}, paths={sample_paths}",
                flush=True,
            )
        if should_skip and self._is_main_process():
            print(
                "[empty-supervision] skip the complete batch on every rank",
                flush=True,
            )
        return should_skip

    @torch.no_grad()
    def has_enough_projected_gaussians(
        self,
        xyz,
        view_c2frustum,
        intrinsic,
        *,
        image_height,
        image_width,
        batch_idx,
        view_idx,
    ):
        """Check the number of Gaussian centers inside one render camera.

        This runs before the CUDA rasterizer. ``xyz`` is expressed in the
        base-frustum coordinate system, while ``view_c2frustum`` maps the
        render camera into that system. Gaussian extent is intentionally not
        considered: this is a cheap safety guard, not a visibility renderer.
        """
        minimum = int(self.trainer.render_min_projected_gaussians)
        if minimum <= 0:
            return True
        frustum2view = torch.linalg.inv(view_c2frustum)
        xyz_view = (
            xyz @ frustum2view[:3, :3].transpose(0, 1)
            + frustum2view[:3, 3]
        )
        z = xyz_view[:, 2]
        safe_z = z.clamp_min(1e-8)
        pixel_x = intrinsic[0] * xyz_view[:, 0] / safe_z + intrinsic[2]
        pixel_y = intrinsic[1] * xyz_view[:, 1] / safe_z + intrinsic[3]
        projected_count = int((
            torch.isfinite(xyz_view).all(dim=-1)
            & (z > 1e-6)
            & (pixel_x >= 0)
            & (pixel_x < int(image_width))
            & (pixel_y >= 0)
            & (pixel_y < int(image_height))
        ).sum().cpu().item())
        enough = projected_count >= minimum
        if not enough and self._is_main_process():
            print(
                f"skip render view batch={batch_idx} view={view_idx}: "
                f"projected_gaussians={projected_count} "
                f"< render_min_projected_gaussians={minimum}"
            )
        return enough

    def _enabled(self, interval, tensor=None):
        t = self.trainer
        return (
            interval > 0
            and t.step % interval == 0
            and self._is_main_process()
            and (tensor is None or tensor.numel() > 0)
        )

    def _write_axis_stats(self, prefix, axis_names, values):
        t = self.trainer
        if not getattr(t, "writer", None):
            return
        for axis, name in enumerate(axis_names):
            for key, tensor in values.items():
                t.writer.add_scalar(
                    f"{prefix}/{name}/{key}", float(tensor[axis].cpu()), t.step
                )

    @torch.no_grad()
    def log_scale_factor_stats(self, decoded_feats):
        t = self.trainer
        if not self._enabled(t.scale_factor_stats_interval, decoded_feats):
            return
        channels_per_head = 14
        required = t.gaussian_heads_per_voxel * channels_per_head
        if decoded_feats.shape[-1] < required:
            raise RuntimeError(
                "Cannot collect scale-factor statistics: decoder has "
                f"{decoded_feats.shape[-1]} channels, expected at least {required} "
                f"for {t.gaussian_heads_per_voxel} heads."
            )
        raw = decoded_feats[:, :required].reshape(
            -1, t.gaussian_heads_per_voxel, channels_per_head
        )[..., 4:7].reshape(-1, 3).detach().float()
        if 0 < t.scale_factor_stats_max_samples < raw.shape[0]:
            stride = math.ceil(raw.shape[0] / t.scale_factor_stats_max_samples)
            raw = raw[::stride][:t.scale_factor_stats_max_samples]
        factors = t.composer._scale_activation(
            torch.ones_like(raw), raw, t.min_scale_resize, t.max_scale_resize
        )
        levels = factors.new_tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        quantiles = torch.quantile(factors, levels, dim=0)
        span = t.max_scale_resize - t.min_scale_resize
        values = {
            "mean": factors.mean(0),
            "std": factors.std(0, unbiased=False),
            "p01": quantiles[0], "p05": quantiles[1], "p25": quantiles[2],
            "p50": quantiles[3], "p75": quantiles[4], "p95": quantiles[5],
            "p99": quantiles[6],
            "near_min": (factors <= t.min_scale_resize + 0.01 * span).float().mean(0),
            "near_max": (factors >= t.max_scale_resize - 0.01 * span).float().mean(0),
        }
        axes = ("x", "y", "z")
        self._write_axis_stats("scale_factor", axes, values)
        print(
            "[scale-factor] "
            f"step={t.step} samples={factors.shape[0]} "
            f"range=({t.min_scale_resize:g},{t.max_scale_resize:g}) "
            + " ".join(
                f"{name}[mean={values['mean'][axis]:.3f},"
                f"p05={values['p05'][axis]:.3f},p50={values['p50'][axis]:.3f},"
                f"p95={values['p95'][axis]:.3f},"
                f"near_min={values['near_min'][axis]:.2%},"
                f"near_max={values['near_max'][axis]:.2%}]"
                for axis, name in enumerate(axes)
            ),
            flush=True,
        )

    @torch.no_grad()
    def log_position_offset_stats(self, decoded_feats):
        t = self.trainer
        if not self._enabled(t.scale_factor_stats_interval, decoded_feats):
            return
        channels_per_head = 14
        required = t.gaussian_heads_per_voxel * channels_per_head
        if decoded_feats.shape[-1] < required:
            raise RuntimeError(
                "Cannot collect position-offset statistics: decoder has "
                f"{decoded_feats.shape[-1]} channels, expected at least {required}."
            )
        raw = decoded_feats[:, :required].reshape(
            -1, t.gaussian_heads_per_voxel, channels_per_head
        )[..., 11:14].reshape(-1, 3).detach().float()
        if 0 < t.scale_factor_stats_max_samples < raw.shape[0]:
            stride = math.ceil(raw.shape[0] / t.scale_factor_stats_max_samples)
            raw = raw[::stride][:t.scale_factor_stats_max_samples]
        offsets = t.composer._xyz_activation(raw)
        levels = offsets.new_tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        quantiles = torch.quantile(offsets, levels, dim=0)
        limit = float(t.position_offset_range)
        values = {
            "mean": offsets.mean(0), "abs_mean": offsets.abs().mean(0),
            "std": offsets.std(0, unbiased=False),
            "p01": quantiles[0], "p05": quantiles[1], "p25": quantiles[2],
            "p50": quantiles[3], "p75": quantiles[4], "p95": quantiles[5],
            "p99": quantiles[6],
            "near_limit": (offsets.abs() >= 0.95 * limit).float().mean(0),
        }
        axes = ("plane", "row", "col")
        self._write_axis_stats("position_offset", axes, values)
        print(
            "[position-offset] "
            f"step={t.step} samples={offsets.shape[0]} range=(-{limit:g},{limit:g}) "
            + " ".join(
                f"{name}[mean={values['mean'][axis]:.3f},"
                f"abs_mean={values['abs_mean'][axis]:.3f},"
                f"p05={values['p05'][axis]:.3f},p50={values['p50'][axis]:.3f},"
                f"p95={values['p95'][axis]:.3f},"
                f"near_limit={values['near_limit'][axis]:.2%}]"
                for axis, name in enumerate(axes)
            ),
            flush=True,
        )

    @torch.no_grad()
    def log_cnn_dino_fusion_stats(
        self, fusion_module, cnn_features, dino_features, tag="cnn_dino_fusion"
    ):
        t = self.trainer
        interval = int(getattr(t, "dino_fusion_stats_interval", 0))
        if not self._enabled(interval) or not hasattr(fusion_module, "gate_statistics"):
            return
        stats = fusion_module.gate_statistics(
            cnn_features.detach(),
            dino_features.detach(),
            max_samples=int(getattr(t, "dino_fusion_stats_max_samples", 8192)),
        )
        if not stats:
            return
        if getattr(t, "writer", None):
            for key, value in stats.items():
                t.writer.add_scalar(f"{tag}/{key}", float(value), t.step)
        print(
            f"[{tag}] step={t.step} samples={int(stats['samples'])} "
            f"dino_mean={stats['dino_weight_mean']:.4f} "
            f"dino_p05={stats['dino_weight_p05']:.4f} "
            f"dino_p50={stats['dino_weight_p50']:.4f} "
            f"dino_p95={stats['dino_weight_p95']:.4f} "
            f"cnn_mean={stats['cnn_weight_mean']:.4f}",
            flush=True,
        )
