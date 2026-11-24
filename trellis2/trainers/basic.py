from abc import abstractmethod
import os
import time
import json
import copy
import threading
import shutil
from functools import partial
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
import gc
from torchvision import utils
from torch.utils.tensorboard import SummaryWriter

from .utils import *
from ..utils.general_utils import *
from ..utils.data_utils import recursive_to_device, cycle, ResumableSampler
from ..utils.dist_utils import *
from ..utils.checkpoint_utils import load_model_checkpoints
from ..utils import grad_clip_utils, elastic_utils
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

# from torch.distributed.fsdp.wrap import auto_wrap, wrap
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload


class BasicTrainer:
    """
    Trainer for basic training loop.

    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        mix_precision_mode (str):
            - None: No mixed precision.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        mix_precision_dtype (str): Mixed precision dtype.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        parallel_mode (str): Parallel mode. Options are 'ddp'.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.
    """

    def __init__(
        self,
        models,
        dataset,
        *,
        output_dir,
        load_dir,
        step,
        max_steps,
        batch_size=None,
        batch_size_per_gpu=None,
        batch_split=None,
        optimizer={},
        lr_scheduler=None,
        elastic=None,
        grad_clip=None,
        ema_rate=0.9999,
        mix_precision_mode="inflat_all",
        mix_precision_dtype="float16",
        fp16_scale_growth=1e-3,
        parallel_mode="ddp",
        finetune_ckpt=None,
        log_param_stats=False,
        prefetch_data=True,
        snapshot_batch_size=4,
        i_print=500,
        i_log=500,
        i_sample=10000,
        i_save=10000,
        i_ddpcheck=10000,
        **kwargs,
    ):
        assert batch_size is not None or batch_size_per_gpu is not None, (
            "Either batch_size or batch_size_per_gpu must be specified."
        )
        self.models = models
        self.dataset = dataset
        self.batch_split = batch_split if batch_split is not None else 1
        self.max_steps = max_steps
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler
        self.elastic_controller_config = elastic
        self.grad_clip = grad_clip
        if ema_rate is None:
            self.ema_rate = []
        elif isinstance(ema_rate, float):
            self.ema_rate = [ema_rate]
        else:
            self.ema_rate = list(ema_rate)
        self.mix_precision_mode = mix_precision_mode
        self.mix_precision_dtype = str_to_dtype(mix_precision_dtype)
        self.fp16_scale_growth = fp16_scale_growth
        self.parallel_mode = parallel_mode
        self.log_param_stats = log_param_stats
        self.prefetch_data = prefetch_data
        self.snapshot_batch_size = snapshot_batch_size
        self.log = []
        if self.prefetch_data:
            self._data_prefetched = None
            self._data_prefetch_thread = None
            self._data_prefetch_error = None

        self.output_dir = output_dir
        self.i_print = i_print
        self.i_log = i_log
        self.i_sample = i_sample
        self.sample_step_offset = int(kwargs.get("sample_step_offset", 0))
        self.i_save = i_save
        self.i_ddpcheck = i_ddpcheck
        self.min_free_disk_gb = float(kwargs.get("min_free_disk_gb", 0.0))
        self.print_microbatch_loss = bool(kwargs.get("print_microbatch_loss", False))
        self.profile_step_time = bool(kwargs.get("profile_step_time", False))
        self.profile_step_interval = int(kwargs.get("profile_step_interval", 50))
        self._last_run_step_profile = None
        self.batch_reuse_steps = max(1, int(kwargs.get("batch_reuse_steps", 1)))
        self.dataloader_num_workers = kwargs.get("dataloader_num_workers", None)
        self.dataloader_prefetch_factor = int(kwargs.get("dataloader_prefetch_factor", 2))
        self.data_sampler_seed = int(kwargs.get("data_sampler_seed", 0))
        # Model/optimizer checkpoints can be resumed on a different dataset.
        # In that case the old sampler cursor refers to a different scene list
        # and must not be restored, while the optimization step is preserved.
        self.reset_data_sampler_on_load = bool(kwargs.get("reset_data_sampler_on_load", False))
        # Optimizer checkpoints also store each parameter group's learning
        # rate.  Normally that value should be restored verbatim.  Controlled
        # resume experiments can explicitly keep the saved Adam moments while
        # applying the learning rate declared by the current config.
        self.override_optimizer_lr_on_load = bool(
            kwargs.get("override_optimizer_lr_on_load", False)
        )
        self.reset_optimizer_on_load = bool(kwargs.get("reset_optimizer_on_load", False))
        # Standalone testers may reuse a trainer subclass as a pure inference
        # engine so model-specific feature/Gaussian construction remains in
        # one implementation. In that mode BasicTrainer must not create any
        # optimizer, scheduler, training DataLoader, EMA buffers, or writer.
        self.inference_only = bool(kwargs.get("inference_only", False))

        if dist.is_initialized():
            # Multi-GPU params
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            self.local_rank = dist.get_rank() % torch.cuda.device_count()
            self.is_master = self.rank == 0
        else:
            # Single-GPU params
            self.world_size = 1
            self.rank = 0
            self.local_rank = 0
            self.is_master = True

        self.batch_size = (
            batch_size if batch_size_per_gpu is None else batch_size_per_gpu * self.world_size
        )
        self.batch_size_per_gpu = (
            batch_size_per_gpu if batch_size_per_gpu is not None else batch_size // self.world_size
        )
        assert self.batch_size % self.world_size == 0, (
            "Batch size must be divisible by the number of GPUs."
        )
        assert self.batch_size_per_gpu % self.batch_split == 0, (
            "Batch size per GPU must be divisible by batch split."
        )

        if self.inference_only:
            self.training_models = self.models
            self.step = 0 if step is None else int(step)
            self.writer = None
            return

        self.init_models_and_more(**kwargs)
        self.prepare_dataloader(**kwargs)

        # Load checkpoint
        self.step = 0
        if load_dir is not None and step is not None:
            self.load(load_dir, step)
        elif finetune_ckpt is not None:
            self.finetune_from(finetune_ckpt)

        if self.is_master:
            os.makedirs(os.path.join(self.output_dir, "ckpts"), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, "samples"), exist_ok=True)
            self.writer = SummaryWriter(os.path.join(self.output_dir, "tb_logs"))

        if self.parallel_mode == "ddp" and self.world_size > 1:
            self.check_ddp()

        if self.is_master:
            print("\n\nTrainer initialized.")
            print(self)
            if self.parallel_mode == "ddp" and self.world_size > 1:
                ddp_buffers = {
                    name: bool(getattr(model, "ddp_broadcast_buffers", True))
                    for name, model in self.models.items()
                }
                print(f"DDP broadcast_buffers: {ddp_buffers}", flush=True)

    def _has_enough_disk_space(self, path=None, purpose="write"):
        """Return False when a disk write should be skipped to protect training."""
        if self.min_free_disk_gb <= 0:
            return True
        path = path or self.output_dir
        probe_path = path
        while not os.path.exists(probe_path):
            parent = os.path.dirname(probe_path)
            if parent == probe_path:
                probe_path = self.output_dir
                break
            probe_path = parent
        free_gb = shutil.disk_usage(probe_path).free / (1024**3)
        if free_gb < self.min_free_disk_gb:
            if self.is_master:
                print(
                    f"\nSkip {purpose} at step {getattr(self, 'step', -1)}: "
                    f"free disk {free_gb:.2f}GB < {self.min_free_disk_gb:.2f}GB "
                    f"on {probe_path}",
                    flush=True,
                )
            return False
        return True

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f"  - Models:")
        for name, model in self.models.items():
            lines.append(f"    - {name}: {model.__class__.__name__}")
        lines.append(f"  - Dataset: {indent(str(self.dataset), 2)}")
        lines.append(f"  - Dataloader:")
        lines.append(f"    - Sampler: {self.dataloader.sampler.__class__.__name__}")
        lines.append(f"    - Num workers: {self.dataloader.num_workers}")
        lines.append(f"  - Number of steps: {self.max_steps}")
        lines.append(f"  - Number of GPUs: {self.world_size}")
        lines.append(f"  - Batch size: {self.batch_size}")
        lines.append(f"  - Batch size per GPU: {self.batch_size_per_gpu}")
        lines.append(f"  - Batch split: {self.batch_split}")
        lines.append(f"  - Optimizer: {self.optimizer.__class__.__name__}")
        lines.append(f"  - Learning rate: {self.optimizer.param_groups[0]['lr']}")
        if self.lr_scheduler_config is not None:
            lines.append(f"  - LR scheduler: {self.lr_scheduler.__class__.__name__}")
        if self.elastic_controller_config is not None:
            lines.append(f"  - Elastic memory: {indent(str(self.elastic_controller), 2)}")
        if self.grad_clip is not None:
            lines.append(f"  - Gradient clip: {indent(str(self.grad_clip), 2)}")
        lines.append(f"  - EMA rate: {self.ema_rate}")
        lines.append(f"  - Mixed precision dtype: {self.mix_precision_dtype}")
        lines.append(f"  - Mixed precision mode: {self.mix_precision_mode}")
        if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
            lines.append(f"  - FP16 scale growth: {self.fp16_scale_growth}")
        lines.append(f"  - Parallel mode: {self.parallel_mode}")
        return "\n".join(lines)

    @property
    def device(self):
        for _, model in self.models.items():
            if hasattr(model, "device"):
                return model.device
        return next(list(self.models.values())[0].parameters()).device

    def init_models_and_more(self, **kwargs):
        """
        Initialize models and more.
        """
        if self.world_size > 1:
            # prepare fsdp
            if self.parallel_mode == "fsdp":
                self.training_models = {
                    name: FSDP(
                        model,
                        auto_wrap_policy=None,
                        device_id=torch.cuda.current_device(),
                        mixed_precision=MixedPrecision(
                            param_dtype=torch.float32,
                            reduce_dtype=torch.float32,
                            buffer_dtype=torch.float32,
                        ),
                        forward_prefetch=False,  # forward 时预取，提升性能
                        backward_prefetch=None,  # backward 时按需预取
                    )
                    for name, model in self.models.items()
                }
            else:
                # Prepare distributed data parallel
                self.training_models = {
                    name: (
                        DDP(
                            model,
                            device_ids=[self.local_rank],
                            output_device=self.local_rank,
                            bucket_cap_mb=128,
                            find_unused_parameters=bool(
                                getattr(model, "ddp_find_unused_parameters", False)
                            ),
                            broadcast_buffers=bool(getattr(model, "ddp_broadcast_buffers", True)),
                        )
                        if any(parameter.requires_grad for parameter in model.parameters())
                        else model
                    )
                    for name, model in self.models.items()
                }
        else:
            self.training_models = (
                self.models
            )  # {name:model.cuda() for name,model in self.models.items()}

        # Build master params
        self.model_params = sum(
            [[p for p in model.parameters() if p.requires_grad] for model in self.models.values()],
            [],
        )
        # Keep the parameter-name mapping paired with ``model_params`` fixed.
        # Some trainers freeze/unfreeze backbones during training. Rebuilding
        # this list from the *current* requires_grad flags while saving shifts
        # master tensors into unrelated state-dict keys and corrupts the
        # checkpoint. The optimizer/master parameter order itself never
        # changes, so its name mapping must not change either.
        self.model_param_names = sum(
            [
                [(name, n) for n, p in model.named_parameters() if p.requires_grad]
                for name, model in self.models.items()
            ],
            [],
        )
        if self.mix_precision_mode == "amp":
            self.master_params = self.model_params
            if self.mix_precision_dtype == torch.float16:
                self.scaler = torch.GradScaler()
        elif self.mix_precision_mode == "inflat_all":
            self.master_params = make_master_params(self.model_params)
            if self.mix_precision_dtype == torch.float16:
                self.log_scale = 10.0
        elif self.mix_precision_mode is None:
            self.master_params = self.model_params
        else:
            raise NotImplementedError(
                f"Mix precision mode {self.mix_precision_mode} is not implemented."
            )

        # Build EMA params
        # TODO: 不使用ema
        if self.is_master:
            self.ema_params = [copy.deepcopy(self.master_params) for _ in self.ema_rate]
            # self.ema_params = None

        # Initialize optimizer
        if hasattr(torch.optim, self.optimizer_config["name"]):
            self.optimizer = getattr(torch.optim, self.optimizer_config["name"])(
                self.master_params, **self.optimizer_config["args"]
            )
        else:
            self.optimizer = globals()[self.optimizer_config["name"]](
                self.master_params, **self.optimizer_config["args"]
            )

        # Initalize learning rate scheduler
        if self.lr_scheduler_config is not None:
            if hasattr(torch.optim.lr_scheduler, self.lr_scheduler_config["name"]):
                self.lr_scheduler = getattr(
                    torch.optim.lr_scheduler, self.lr_scheduler_config["name"]
                )(self.optimizer, **self.lr_scheduler_config["args"])
            else:
                self.lr_scheduler = globals()[self.lr_scheduler_config["name"]](
                    self.optimizer, **self.lr_scheduler_config["args"]
                )

        # Initialize elastic memory controller
        if self.elastic_controller_config is not None:
            assert any(
                [
                    isinstance(
                        model,
                        (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin),
                    )
                    for model in self.models.values()
                ]
            ), (
                "No elastic module found in models, please inherit from ElasticModule or ElasticModuleMixin"
            )
            self.elastic_controller = getattr(
                elastic_utils, self.elastic_controller_config["name"]
            )(**self.elastic_controller_config["args"])
            for model in self.models.values():
                if isinstance(
                    model,
                    (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin),
                ):
                    model.register_memory_controller(self.elastic_controller)

        # Initialize gradient clipper
        if self.grad_clip is not None:
            if isinstance(self.grad_clip, (float, int)):
                self.grad_clip = float(self.grad_clip)
            else:
                self.grad_clip = getattr(grad_clip_utils, self.grad_clip["name"])(
                    **self.grad_clip["args"]
                )

    def prepare_dataloader(self, **kwargs):
        """
        Prepare dataloader.
        """
        self.data_sampler = ResumableSampler(
            self.dataset,
            shuffle=True,
            seed=int(self.data_sampler_seed),
        )

        num_workers = (
            int(self.dataloader_num_workers)
            if self.dataloader_num_workers is not None
            else int(np.ceil(os.cpu_count() / torch.cuda.device_count()))
        )
        dataloader_kwargs = {
            "batch_size": self.batch_size_per_gpu,
            "num_workers": num_workers,
            "pin_memory": True,
            "drop_last": True,
            "collate_fn": self.dataset.collate_fn if hasattr(self.dataset, "collate_fn") else None,
            "sampler": self.data_sampler,
        }
        if num_workers > 0:
            dataloader_kwargs["persistent_workers"] = True
            dataloader_kwargs["prefetch_factor"] = self.dataloader_prefetch_factor

        self.dataloader = DataLoader(
            self.dataset,
            **dataloader_kwargs,
        )
        self.data_iterator = cycle(self.dataloader)

    def _master_params_to_state_dicts(self, master_params):
        """
        Convert master params to dict of state_dicts.
        """
        if self.mix_precision_mode == "inflat_all":
            master_params = unflatten_master_params(self.model_params, master_params)
        state_dicts = {name: model.state_dict() for name, model in self.models.items()}
        for i, (model_name, param_name) in enumerate(self.model_param_names):
            state_dicts[model_name][param_name] = master_params[i]
        return state_dicts

    def _state_dicts_to_master_params(self, master_params, state_dicts):
        """
        Convert a state_dict to master params.
        """
        params = [state_dicts[name][param_name] for name, param_name in self.model_param_names]
        if self.mix_precision_mode == "inflat_all":
            model_params_to_master_params(params, master_params)
        else:
            for i, param in enumerate(params):
                master_params[i].data.copy_(param.data)

    def load(self, load_dir, step=0):
        """
        Load a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print(f"\nLoading checkpoint from step {step}...", end="")

        model_ckpts, skipped_model_ckpts, migrated_model_ckpts = load_model_checkpoints(
            self.models,
            load_dir,
            step,
            map_location=self.device,
            strict=True,
        )
        if self.is_master:
            for name in skipped_model_ckpts:
                print(
                    f"\n  - {name}: checkpoint missing, keep current initialization.",
                    end="",
                )
        if len(model_ckpts) == len(self.models) and len(migrated_model_ckpts) == 0:
            self._state_dicts_to_master_params(self.master_params, model_ckpts)
        else:
            if self.mix_precision_mode == "inflat_all":
                model_params_to_master_params(self.model_params, self.master_params)
            elif self.mix_precision_mode is None:
                self.master_params = self.model_params
            elif self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
                self.master_params = self.model_params
        del model_ckpts

        if self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = {}
                for name, model in self.models.items():
                    if name in skipped_model_ckpts:
                        continue
                    ema_ckpt = torch.load(
                        os.path.join(load_dir, "ckpts", f"{name}_ema{ema_rate}_step{step:07d}.pt"),
                        map_location=self.device,
                        weights_only=True,
                    )
                    ema_ckpts[name] = ema_ckpt
                if len(ema_ckpts) == len(self.models):
                    self._state_dicts_to_master_params(self.ema_params[i], ema_ckpts)
                elif self.mix_precision_mode == "inflat_all":
                    model_params_to_master_params(self.model_params, self.ema_params[i])
                del ema_ckpts

        misc_ckpt = torch.load(
            read_file_dist(os.path.join(load_dir, "ckpts", f"misc_step{step:07d}.pt")),
            map_location=torch.device("cpu"),
            weights_only=False,
        )
        # A newly introduced allow_missing_checkpoint model changes the
        # flattened optimizer parameter/state length even when AdamW still has
        # the same number of parameter groups.  load_state_dict may therefore
        # appear to succeed and fail only later inside optimizer.step().
        # Never reuse stale optimizer moments when any model checkpoint was
        # intentionally skipped; all model weights above are still restored.
        optimizer_incompatible_models = skipped_model_ckpts + migrated_model_ckpts
        if self.reset_optimizer_on_load:
            if self.is_master:
                print(
                    "\n  - optimizer: reset as requested; keep freshly initialized optimizer.",
                    end="",
                )
        elif len(optimizer_incompatible_models) > 0:
            if self.is_master:
                print(
                    f"\n  - optimizer: incompatible with new/migrated model(s) "
                    f"{optimizer_incompatible_models}, "
                    "keep freshly initialized optimizer.",
                    end="",
                )
        else:
            self.optimizer.load_state_dict(misc_ckpt["optimizer"])
            if self.override_optimizer_lr_on_load:
                configured_lr = float(self.optimizer_config["args"]["lr"])
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = configured_lr
                if self.is_master:
                    print(
                        f"\n  - optimizer learning rate overridden after resume: {configured_lr:g}",
                        end="",
                    )
        self.step = misc_ckpt["step"]
        if self.reset_data_sampler_on_load:
            self.data_sampler.epoch = 0
            self.data_sampler.idx = 0
            if self.is_master:
                print("\n  - data sampler: reset for the new dataset.", end="")
        else:
            self.data_sampler.load_state_dict(misc_ckpt["data_sampler"])
        if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
            self.scaler.load_state_dict(misc_ckpt["scaler"])
        elif self.mix_precision_mode == "inflat_all" and self.mix_precision_dtype == torch.float16:
            self.log_scale = misc_ckpt["log_scale"]
        if self.lr_scheduler_config is not None:
            self.lr_scheduler.load_state_dict(misc_ckpt["lr_scheduler"])
        if self.elastic_controller_config is not None:
            self.elastic_controller.load_state_dict(misc_ckpt["elastic_controller"])
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            self.grad_clip.load_state_dict(misc_ckpt["grad_clip"])
        del misc_ckpt

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print(" Done.")

        if self.world_size > 1:
            self.check_ddp()

    def save(self, non_blocking=True):
        """
        Save a checkpoint.
        Should be called only by the rank 0 process.
        """
        assert self.is_master, "save() should be called only by the rank 0 process."
        ckpt_dir = os.path.join(self.output_dir, "ckpts")
        if not self._has_enough_disk_space(ckpt_dir, "checkpoint save"):
            return
        print(f"\nSaving checkpoint at step {self.step}...", end="")

        model_ckpts = self._master_params_to_state_dicts(self.master_params)
        for name, model_ckpt in model_ckpts.items():
            model_ckpt = {k: v.cpu() for k, v in model_ckpt.items()}  # Move to CPU for saving
            if non_blocking:
                threading.Thread(
                    target=torch.save,
                    args=(
                        model_ckpt,
                        os.path.join(self.output_dir, "ckpts", f"{name}_step{self.step:07d}.pt"),
                    ),
                ).start()
            else:
                torch.save(
                    model_ckpt,
                    os.path.join(self.output_dir, "ckpts", f"{name}_step{self.step:07d}.pt"),
                )

        for i, ema_rate in enumerate(self.ema_rate):
            ema_ckpts = self._master_params_to_state_dicts(self.ema_params[i])
            for name, ema_ckpt in ema_ckpts.items():
                ema_ckpt = {k: v.cpu() for k, v in ema_ckpt.items()}  # Move to CPU for saving
                if non_blocking:
                    threading.Thread(
                        target=torch.save,
                        args=(
                            ema_ckpt,
                            os.path.join(
                                self.output_dir,
                                "ckpts",
                                f"{name}_ema{ema_rate}_step{self.step:07d}.pt",
                            ),
                        ),
                    ).start()
                else:
                    torch.save(
                        ema_ckpt,
                        os.path.join(
                            self.output_dir,
                            "ckpts",
                            f"{name}_ema{ema_rate}_step{self.step:07d}.pt",
                        ),
                    )

        misc_ckpt = {
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "data_sampler": self.data_sampler.state_dict(),
        }
        if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
            misc_ckpt["scaler"] = self.scaler.state_dict()
        elif self.mix_precision_mode == "inflat_all" and self.mix_precision_dtype == torch.float16:
            misc_ckpt["log_scale"] = self.log_scale
        if self.lr_scheduler_config is not None:
            misc_ckpt["lr_scheduler"] = self.lr_scheduler.state_dict()
        if self.elastic_controller_config is not None:
            misc_ckpt["elastic_controller"] = self.elastic_controller.state_dict()
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            misc_ckpt["grad_clip"] = self.grad_clip.state_dict()
        if non_blocking:
            threading.Thread(
                target=torch.save,
                args=(
                    misc_ckpt,
                    os.path.join(self.output_dir, "ckpts", f"misc_step{self.step:07d}.pt"),
                ),
            ).start()
        else:
            torch.save(
                misc_ckpt,
                os.path.join(self.output_dir, "ckpts", f"misc_step{self.step:07d}.pt"),
            )
        print(" Done.")

    def finetune_from(self, finetune_ckpt):
        """
        Finetune from a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print("\nFinetuning from:")
            for name, path in finetune_ckpt.items():
                if name == "_replace_":
                    continue
                print(f"  - {name}: {path}")

        model_ckpts = {}
        for name, model in self.models.items():
            model_state_dict = model.state_dict()
            if name in finetune_ckpt:
                loaded_ckpt = torch.load(
                    read_file_dist(finetune_ckpt[name]),
                    map_location=self.device,
                    weights_only=True,
                )
                # Start from the current initialization and only overwrite
                # tensors that are present in both models with exactly the
                # same shape.  This makes finetuning robust when a new
                # experiment changes latent width, subdivision heads, or
                # swaps a skip decoder for a plain sparse decoder: inherited
                # layers are reused while new/incompatible layers stay
                # freshly initialized.
                model_ckpt = dict(model_state_dict)
                loaded_keys = set(loaded_ckpt.keys())
                used_keys = set()
                for k, v in loaded_ckpt.items():
                    if k not in model_state_dict:
                        if self.is_master:
                            print(f"Warning: {k} not found in model_state_dict, skipped.")
                    elif v.shape != model_state_dict[k].shape:
                        if self.is_master:
                            print(
                                f"Warning: {k} shape mismatch, {v.shape} vs {model_state_dict[k].shape}, skipped."
                            )
                    else:
                        model_ckpt[k] = v
                        used_keys.add(k)
                if self.is_master:
                    missing_from_loaded = sorted(set(model_state_dict.keys()) - loaded_keys)
                    if missing_from_loaded:
                        print(
                            f"Warning: {name} has {len(missing_from_loaded)} new keys not in checkpoint, "
                            "kept current initialization."
                        )
                    print(
                        f"  - {name}: loaded {len(used_keys)}/{len(model_state_dict)} compatible tensors."
                    )
                model_ckpts[name] = model_ckpt
                model.load_state_dict(model_ckpt)
            else:
                if self.is_master:
                    print(f"Warning: {name} not found in finetune_ckpt, skipped.")
                model_ckpts[name] = model_state_dict
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        if self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                self._state_dicts_to_master_params(self.ema_params[i], model_ckpts)
        del model_ckpts

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print("Done.")

        if self.world_size > 1:
            self.check_ddp()

    @abstractmethod
    def run_snapshot(self, num_samples, batch_size=4, verbose=False, **kwargs):
        """
        Run a snapshot of the model.
        """
        pass

    @torch.no_grad()
    def visualize_sample(self, sample):
        """
        Convert a sample to an image.
        """
        if hasattr(self.dataset, "visualize_sample"):
            return self.dataset.visualize_sample(sample)
        else:
            return sample

    @torch.no_grad()
    def snapshot_dataset(self, num_samples=100, batch_size=4):
        """
        Sample images from the dataset.
        """
        if self.is_master and not self._has_enough_disk_space(
            os.path.join(self.output_dir, "samples"), "dataset snapshot"
        ):
            return
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            num_workers=1,
            shuffle=True,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, "collate_fn") else None,
        )
        save_cfg = {}
        for i in range(0, num_samples, batch_size):
            data = next(iter(dataloader))
            data = {k: v[: min(num_samples - i, batch_size)] for k, v in data.items()}
            data = recursive_to_device(data, self.device)
            vis = self.visualize_sample(data)
            if isinstance(vis, dict):
                for k, v in vis.items():
                    if f"dataset_{k}" not in save_cfg:
                        save_cfg[f"dataset_{k}"] = []
                    save_cfg[f"dataset_{k}"].append(v)
            else:
                if "dataset" not in save_cfg:
                    save_cfg["dataset"] = []
                save_cfg["dataset"].append(vis)
        for name, image in save_cfg.items():
            utils.save_image(
                torch.cat(image, dim=0),
                os.path.join(self.output_dir, "samples", f"{name}.jpg"),
                nrow=int(np.sqrt(num_samples)),
                normalize=True,
                value_range=self.dataset.value_range,
            )

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=4, batch_size=1, verbose=False):
        """
        Sample images from the model.
        NOTE: This function should be called by all processes.
        """
        if self.is_master:
            print(f"\nSampling {num_samples} images...", end="")

        if suffix is None:
            suffix = f"step{self.step:07d}"

        # Assign tasks
        num_samples_per_process = int(np.ceil(num_samples / self.world_size))
        amp_context = (
            partial(torch.autocast, device_type="cuda", dtype=self.mix_precision_dtype)
            if self.mix_precision_mode == "amp"
            else nullcontext
        )
        with amp_context():
            samples = self.run_snapshot(
                num_samples_per_process, batch_size=batch_size, verbose=verbose
            )

        # Preprocess images
        for key in list(samples.keys()):
            if samples[key]["type"] == "sample":
                vis = self.visualize_sample(samples[key]["value"])
                if isinstance(vis, dict):
                    for k, v in vis.items():
                        samples[f"{key}_{k}"] = {"value": v, "type": "image"}
                    del samples[key]
                else:
                    samples[key] = {"value": vis, "type": "image"}

        # Gather results
        if self.world_size > 1:
            for key in samples.keys():
                samples[key]["value"] = samples[key]["value"].contiguous()
                if self.is_master:
                    all_images = [
                        torch.empty_like(samples[key]["value"]) for _ in range(self.world_size)
                    ]
                else:
                    all_images = []
                dist.gather(samples[key]["value"], all_images, dst=0)
                if self.is_master:
                    samples[key]["value"] = torch.cat(all_images, dim=0)[:num_samples]

        # Save images
        if self.is_master:
            if not self._has_enough_disk_space(
                os.path.join(self.output_dir, "samples", suffix), "sample snapshot"
            ):
                print(" Skipped.")
                return
            os.makedirs(os.path.join(self.output_dir, "samples", suffix), exist_ok=True)
            for key in samples.keys():
                if samples[key]["type"] == "image":
                    utils.save_image(
                        samples[key]["value"],
                        os.path.join(self.output_dir, "samples", suffix, f"{key}_{suffix}.jpg"),
                        nrow=int(np.sqrt(num_samples)),
                        normalize=True,
                        value_range=self.dataset.value_range,
                    )
                elif samples[key]["type"] == "number":
                    min = samples[key]["value"].min()
                    max = samples[key]["value"].max()
                    images = (samples[key]["value"] - min) / (max - min)
                    images = utils.make_grid(
                        images,
                        nrow=int(np.sqrt(num_samples)),
                        normalize=False,
                    )
                    save_image_with_notes(
                        images,
                        os.path.join(self.output_dir, "samples", suffix, f"{key}_{suffix}.jpg"),
                        notes=f"{key} min: {min}, max: {max}",
                    )

        if self.is_master:
            print(" Done.")

    def update_ema(self):
        # TODO: 显存不够 取消ema
        # pass
        # """
        # Update exponential moving average.
        # Should only be called by the rank 0 process.
        # """
        # assert self.is_master, 'update_ema() should be called only by the rank 0 process.'
        # for i, ema_rate in enumerate(self.ema_rate):
        #     for master_param, ema_param in zip(self.master_params, self.ema_params[i]):
        #         ema_param.detach().mul_(ema_rate).add_(master_param, alpha=1.0 - ema_rate)
        pass

    def check_fsdp(fsdp_model: FSDP, chunk_size: int = 10000000, is_master: bool = False):
        """
        Check if FSDP parameters are consistent across ranks.
        fsdp_model: 已经 FSDP 包装的模型
        chunk_size: 分块大小，避免 OOM
        is_master: 是否是 rank 0，用于打印信息
        """
        if is_master:
            print("\nPerforming FSDP check...")

        # 确保所有 rank 的参数状态同步
        fsdp_model._sync_module_states()

        # barrier 确保同步
        dist.barrier()

        try:
            # 遍历所有参数
            for name, p in fsdp_model.named_parameters():
                if p is None:
                    continue  # CPU offload 下有些 shard 在别的 rank
                numel = p.numel()
                for i in range(0, numel, chunk_size):
                    sub_size = min(chunk_size, numel - i)
                    sub_p = p.detach().view(-1)[i : i + sub_size].clone().cpu()  # 全部搬到 CPU
                    # gather 所有 rank 的块
                    sub_p_gather = [torch.empty_like(sub_p) for _ in range(dist.get_world_size())]
                    dist.all_gather(sub_p_gather, sub_p)
                    # 检查是否完全一致
                    assert all(
                        torch.allclose(sub_p, sub_p_gather[r], atol=1e-6)
                        for r in range(dist.get_world_size())
                    ), f"Parameter {name} is not consistent across ranks"

            if is_master:
                print("All FSDP parameters are consistent across ranks ✅")

        except AssertionError as e:
            if is_master:
                print(f"\033[91mFSDP check failed: {e}\033[0m")
            raise e

        dist.barrier()

    def check_ddp(self):
        """
        Check if DDP is working properly.
        Should be called by all process.
        """
        if self.is_master:
            print("\nPerforming DDP check...")

        if self.is_master:
            print("Checking if parameters are consistent across processes...")
        dist.barrier()
        try:
            for p in self.master_params:
                # split to avoid OOM
                for i in range(0, p.numel(), 10000000):
                    sub_size = min(10000000, p.numel() - i)
                    sub_p = p.detach().view(-1)[i : i + sub_size]
                    # gather from all processes
                    sub_p_gather = [torch.empty_like(sub_p) for _ in range(self.world_size)]
                    dist.all_gather(sub_p_gather, sub_p)
                    # check if equal
                    assert all(
                        [torch.equal(sub_p, sub_p_gather[i]) for i in range(self.world_size)]
                    ), "parameters are not consistent across processes"
        except AssertionError as e:
            if self.is_master:
                print(f"\n\033[91mError: {e}\033[0m")
                print("DDP check failed.")
            raise e

        dist.barrier()
        if self.is_master:
            print("Done.")

    @abstractmethod
    def training_losses(**mb_data):
        """
        Compute training losses.
        """
        pass

    def _prefetch_data_worker(self):
        try:
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
            self._data_prefetched = recursive_to_device(
                next(self.data_iterator), self.device, non_blocking=True
            )
            self._data_prefetch_error = None
        except BaseException as error:
            self._data_prefetched = None
            self._data_prefetch_error = error

    def _start_data_prefetch(self):
        if not self.prefetch_data:
            return
        if self._data_prefetched is not None:
            return
        if self._data_prefetch_thread is not None and self._data_prefetch_thread.is_alive():
            return
        self._data_prefetch_error = None
        self._data_prefetch_thread = threading.Thread(
            target=self._prefetch_data_worker, daemon=True
        )
        self._data_prefetch_thread.start()

    def _join_data_prefetch(self):
        if not self.prefetch_data:
            return
        if self._data_prefetch_thread is None:
            return
        self._data_prefetch_thread.join()
        self._data_prefetch_thread = None
        if self._data_prefetch_error is not None:
            error = self._data_prefetch_error
            self._data_prefetch_error = None
            raise error

    def _wait_data_prefetch(self):
        # A worker stores ``_data_prefetched`` immediately before its thread
        # exits.  Consuming that value without joining leaves a short race:
        # ``_start_data_prefetch`` can still observe the old worker as alive,
        # skip starting the next worker, and the following iteration receives
        # None.  Always retire the producer thread before consuming its value.
        if self._data_prefetch_thread is None and self._data_prefetched is None:
            self._start_data_prefetch()
        self._join_data_prefetch()
        data = self._data_prefetched
        self._data_prefetched = None
        if data is None:
            raise RuntimeError("Data prefetch completed without producing a batch.")
        return data

    def load_data(self):
        """
        Load data.
        """
        if self.prefetch_data:
            data = self._wait_data_prefetch()
            self._start_data_prefetch()
        else:
            data = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)

        # if the data is a dict, we need to split it into multiple dicts with batch_size_per_gpu
        if isinstance(data, dict):
            if self.batch_split == 1:
                data_list = [data]
            else:
                batch_size = list(data.values())[0].shape[0]
                data_list = [
                    {
                        k: v[
                            i * batch_size // self.batch_split : (i + 1)
                            * batch_size
                            // self.batch_split
                        ]
                        for k, v in data.items()
                    }
                    for i in range(self.batch_split)
                ]
        elif isinstance(data, list):
            data_list = data
        else:
            raise ValueError("Data must be a dict or a list of dicts.")

        return data_list

    def _summarize_debug_value(self, value):
        if isinstance(value, torch.Tensor):
            return {
                "type": "Tensor",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
        if hasattr(value, "feats") and hasattr(value, "coords"):
            return {
                "type": type(value).__name__,
                "feats_shape": list(value.feats.shape),
                "coords_shape": list(value.coords.shape),
                "feats_dtype": str(value.feats.dtype),
                "device": str(value.feats.device),
            }
        if isinstance(value, (list, tuple)):
            if len(value) > 8:
                preview = list(value[:8]) + [f"... total={len(value)}"]
            else:
                preview = list(value)
            return preview
        return value

    def _print_batch_debug_info(self, mb_data, microbatch_idx, error):
        rank = getattr(self, "rank", 0)
        paths = mb_data.get("x_path", None) if isinstance(mb_data, dict) else None
        print("\n[train-data-error]", flush=True)
        print(f"  rank={rank} step={self.step} microbatch={microbatch_idx}", flush=True)
        print(f"  error={type(error).__name__}: {error}", flush=True)
        print(f"  x_path={paths}", flush=True)
        if isinstance(mb_data, dict):
            for key in sorted(mb_data.keys()):
                if key == "x_path":
                    continue
                try:
                    summary = self._summarize_debug_value(mb_data[key])
                except Exception as summary_error:
                    summary = f"<failed to summarize: {summary_error}>"
                print(f"  {key}: {summary}", flush=True)
        print("[train-data-error-end]\n", flush=True)

    def run_step(self, data_list):
        """
        Run a training step.
        """

        def sync_if_profile():
            if self.profile_step_time and torch.cuda.is_available():
                torch.cuda.synchronize()

        step_profile = {
            "forward": 0.0,
            "backward": 0.0,
            "grad_clip": 0.0,
            "optimizer": 0.0,
            "ema": 0.0,
        }
        step_log = {"loss": {}, "status": {}}
        amp_context = (
            partial(torch.autocast, device_type="cuda", dtype=self.mix_precision_dtype)
            if self.mix_precision_mode == "amp"
            else nullcontext
        )
        elastic_controller_context = (
            self.elastic_controller.record
            if self.elastic_controller_config is not None
            else nullcontext
        )

        # Train
        losses = []
        statuses = []
        elastic_controller_logs = []
        skip_optimizer_step = False
        # Do not carry the previous step's dense gradient buffers through the
        # next forward. Backward recreates them before they are consumed.
        zero_grad(self.model_params, set_to_none=True)
        for i, mb_data in enumerate(data_list):
            ## sync at the end of each batch split
            sync_contexts = (
                [
                    getattr(self.training_models[name], "no_sync", nullcontext)
                    for name in self.training_models
                ]
                if i != len(data_list) - 1 and self.world_size > 1
                else [nullcontext]
            )
            try:
                with nested_contexts(*sync_contexts), elastic_controller_context():
                    with amp_context():
                        sync_if_profile()
                        time_forward_start = time.time()
                        loss, status = self.training_losses(**mb_data)
                        skip_microbatch = bool(status.pop("_skip_optimizer_step", False))
                        l = loss["loss"] / len(data_list)
                        sync_if_profile()
                        step_profile["forward"] += time.time() - time_forward_start
                        if self.print_microbatch_loss:
                            print(l)
                    if not skip_microbatch:
                        sync_if_profile()
                        time_backward_start = time.time()
                        if (
                            self.mix_precision_mode == "amp"
                            and self.mix_precision_dtype == torch.float16
                        ):
                            self.scaler.scale(l).backward()
                        elif (
                            self.mix_precision_mode == "inflat_all"
                            and self.mix_precision_dtype == torch.float16
                        ):
                            scaled_l = l * (2**self.log_scale)
                            scaled_l.backward()
                        else:
                            l.backward()
                        sync_if_profile()
                        step_profile["backward"] += time.time() - time_backward_start
            except Exception as error:
                self._print_batch_debug_info(mb_data, i, error)
                raise
            ## log
            losses.append(
                dict_foreach(loss, lambda x: x.item() if isinstance(x, torch.Tensor) else x)
            )
            statuses.append(
                dict_foreach(status, lambda x: x.item() if isinstance(x, torch.Tensor) else x)
            )
            if self.elastic_controller_config is not None:
                elastic_controller_logs.append(self.elastic_controller.log())
            if skip_microbatch:
                # All ranks made the same skip decision.  Do not backward the
                # zero loss through the large sparse/render graph: backward
                # itself can OOM after a renderer OOM.  DDP permits discarding
                # a forward graph when every rank skips it consistently.
                skip_optimizer_step = True
                zero_grad(self.model_params, set_to_none=True)
                del l, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break
        ## gradient clip
        if self.grad_clip is not None and not skip_optimizer_step:
            sync_if_profile()
            time_grad_clip_start = time.time()
            if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
                self.scaler.unscale_(self.optimizer)
            elif self.mix_precision_mode == "inflat_all":
                model_grads_to_master_grads(self.model_params, self.master_params)
                if self.mix_precision_dtype == torch.float16:
                    self.master_params[0].grad.mul_(1.0 / (2**self.log_scale))
            if isinstance(self.grad_clip, float):
                grad_norm = torch.nn.utils.clip_grad_norm_(self.master_params, self.grad_clip)
            else:
                grad_norm = self.grad_clip(self.master_params)
            if torch.isfinite(grad_norm):
                statuses[-1]["grad_norm"] = grad_norm.item()
            sync_if_profile()
            step_profile["grad_clip"] += time.time() - time_grad_clip_start
        ## step
        if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
            prev_scale = self.scaler.get_scale()
        elif self.mix_precision_mode == "inflat_all" and self.mix_precision_dtype == torch.float16:
            prev_scale = 2**self.log_scale
        else:
            prev_scale = 1.0
        sync_if_profile()
        time_optimizer_start = time.time()
        if skip_optimizer_step:
            pass
        elif self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif self.mix_precision_mode == "inflat_all":
            if self.mix_precision_dtype == torch.float16:
                if model_grads_are_finite(self.model_params):
                    if self.grad_clip is None:
                        model_grads_to_master_grads(self.model_params, self.master_params)
                        self.master_params[0].grad.mul_(1.0 / (2**self.log_scale))
                    self.optimizer.step()
                    master_params_to_model_params(self.model_params, self.master_params)
                    self.log_scale += self.fp16_scale_growth
                else:
                    print("log scale减小0.1")
                    self.log_scale -= 0.1
            else:
                if self.grad_clip is None:
                    model_grads_to_master_grads(self.model_params, self.master_params)
                if model_grads_are_finite(self.master_params):
                    self.optimizer.step()
                    master_params_to_model_params(self.model_params, self.master_params)
                else:
                    print("\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m")
        else:
            if model_grads_are_finite(self.model_params):
                self.optimizer.step()
            else:
                print("\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m")
        sync_if_profile()
        step_profile["optimizer"] += time.time() - time_optimizer_start
        ## adjust learning rate
        if self.lr_scheduler_config is not None and not skip_optimizer_step:
            statuses[-1]["lr"] = self.lr_scheduler.get_last_lr()[0]
            self.lr_scheduler.step()

        # Logs
        step_log["loss"] = dict_reduce(losses, lambda x: np.mean(x))
        step_log["status"] = dict_reduce(
            statuses,
            lambda x: np.mean(x),
            special_func={"min": lambda x: np.min(x), "max": lambda x: np.max(x)},
        )
        if self.elastic_controller_config is not None:
            step_log["elastic"] = dict_reduce(elastic_controller_logs, lambda x: np.mean(x))
        if self.grad_clip is not None:
            step_log["grad_clip"] = (
                self.grad_clip if isinstance(self.grad_clip, float) else self.grad_clip.log()
            )

        # Check grad and norm of each param
        if self.log_param_stats:
            param_norms = {}
            param_grads = {}
            for model_name, model in self.models.items():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param_norms[f"{model_name}.{name}"] = param.norm().item()
                        if param.grad is not None and torch.isfinite(param.grad).all():
                            param_grads[f"{model_name}.{name}"] = (
                                param.grad.norm().item() / prev_scale
                            )
            step_log["param_norms"] = param_norms
            step_log["param_grads"] = param_grads

        # Gradients are no longer needed after clipping, optimizer.step and
        # optional statistics. In inflat_all mode the flattened FP32 master
        # gradient is especially large, so release both representations before
        # the next batch/prefetch overlap instead of keeping zero-filled buffers.
        zero_grad(self.model_params, set_to_none=True)
        if self.mix_precision_mode == "inflat_all":
            for master_param in self.master_params:
                master_param.grad = None

        # Update exponential moving average
        if self.is_master and not skip_optimizer_step:
            sync_if_profile()
            time_ema_start = time.time()
            self.update_ema()
            sync_if_profile()
            step_profile["ema"] += time.time() - time_ema_start

        self._last_run_step_profile = step_profile

        return step_log

    def save_logs(self):
        if not self._has_enough_disk_space(self.output_dir, "training log"):
            self.log = []
            return
        log_str = "\n".join(
            [
                f"{step}: {json.dumps(dict_foreach(log, lambda x: float(x)))}"
                for step, log in self.log
            ]
        )
        with open(os.path.join(self.output_dir, "log.txt"), "a") as log_file:
            log_file.write(log_str + "\n")

        # show with mlflow
        log_show = [l for _, l in self.log if not dict_any(l, lambda x: np.isnan(x))]
        log_show = dict_reduce(log_show, lambda x: np.mean(x))
        log_show = dict_flatten(log_show, sep="/")
        for key, value in log_show.items():
            self.writer.add_scalar(key, value, self.step)
        self.log = []

    def check_abort(self):
        """
        Check if training should be aborted due to certain conditions.
        """
        # 1. If log_scale in inflat_all mode is less than 0
        if (
            self.mix_precision_dtype == torch.float16
            and self.mix_precision_mode == "inflat_all"
            and self.log_scale < 0
        ):
            if self.is_master:
                print("\n\n\033[91m")
                print(f"ABORT: log_scale in inflat_all mode is less than 0 at step {self.step}.")
                print(
                    "This indicates that the model is diverging. You should look into the model and the data."
                )
                print("\033[0m")
                self.save(non_blocking=False)
                self.save_logs()
            if self.world_size > 1:
                dist.barrier()
            raise ValueError("ABORT: log_scale in inflat_all mode is less than 0.")

    def run(self):
        """
        Run training.
        """
        # TODO: 暂时不可视化
        # if self.is_master:
        #     print('\nStarting training...')
        #     self.snapshot_dataset(batch_size=self.snapshot_batch_size)
        # if self.step == 0:
        #     self.snapshot(suffix='init', batch_size=self.snapshot_batch_size)
        # else: # resume
        #     self.snapshot(suffix=f'resume_step{self.step:07d}', batch_size=self.snapshot_batch_size)

        time_last_print = 0.0
        time_elapsed = 0.0
        cached_data_list = None
        cached_data_reuse_left = 0

        # Explicit validation at the current checkpoint belongs before the
        # first optimizer update.  In particular, validation_steps=[0]
        # captures the true initialization rather than the model after step 0.
        validation_steps = tuple(getattr(self, "validation_steps", ()))
        if hasattr(self, "maybe_run_validation") and self.step in validation_steps:
            self.maybe_run_validation()

        while self.step < self.max_steps:
            time_start = time.time()

            if cached_data_list is None or cached_data_reuse_left <= 0:
                time_load_start = time.time()
                cached_data_list = self.load_data()
                cached_data_reuse_left = self.batch_reuse_steps
                time_after_load = time.time()
            else:
                time_load_start = time_start
                time_after_load = time_start
            data_list = cached_data_list
            cached_data_reuse_left -= 1

            step_log = self.run_step(data_list)
            time_end = time.time()
            time_elapsed += time_end - time_start

            self.step += 1

            # Print progress
            if self.is_master and self.step % self.i_print == 0:
                speed = self.i_print / (time_elapsed - time_last_print) * 3600
                columns = [
                    f"Step: {self.step}/{self.max_steps} ({self.step / self.max_steps * 100:.2f}%)",
                    f"Elapsed: {time_elapsed / 3600:.2f} h",
                    f"Speed: {speed:.2f} steps/h",
                    f"ETA: {(self.max_steps - self.step) / speed:.2f} h",
                ]
                print(" | ".join([c.ljust(25) for c in columns]), flush=True)
                time_last_print = time_elapsed

            if (
                self.profile_step_time
                and self.is_master
                and self.step % self.profile_step_interval == 0
            ):
                run_step_profile = self._last_run_step_profile or {}
                data_profile = getattr(self, "_last_data_profile", {}) or {}
                data_load = time_after_load - time_load_start
                total_step = time_end - time_start
                train_step = total_step - data_load
                columns = [
                    f"step={self.step}",
                    f"total={total_step:.3f}s",
                    f"data_load={data_load:.3f}s",
                    f"dataset_collate={data_profile.get('dataset_collate', 0.0):.3f}s",
                    f"h2d={data_profile.get('h2d', 0.0):.3f}s",
                    f"train_step={train_step:.3f}s",
                    f"forward={run_step_profile.get('forward', 0.0):.3f}s",
                    f"backward={run_step_profile.get('backward', 0.0):.3f}s",
                    f"grad_clip={run_step_profile.get('grad_clip', 0.0):.3f}s",
                    f"optimizer={run_step_profile.get('optimizer', 0.0):.3f}s",
                    f"ema={run_step_profile.get('ema', 0.0):.3f}s",
                ]
                print("[step-profile] " + ", ".join(columns), flush=True)

            # Check ddp
            if (
                self.parallel_mode == "ddp"
                and self.world_size > 1
                and self.i_ddpcheck is not None
                and self.step % self.i_ddpcheck == 0
            ):
                self.check_ddp()

            # # Sample images

            if self.i_sample and (self.step - self.sample_step_offset) % self.i_sample == 0:
                self._join_data_prefetch()
                self.snapshot()
                self._start_data_prefetch()

            if self.is_master:
                self.log.append((self.step, {}))

                # Log time
                self.log[-1][1]["time"] = {
                    "step": time_end - time_start,
                    "data_load": time_after_load - time_load_start,
                    "train_step": time_end - time_after_load,
                    "elapsed": time_elapsed,
                }
                if self.profile_step_time and self._last_run_step_profile is not None:
                    self.log[-1][1]["time"].update(self._last_run_step_profile)

                # Log losses
                if step_log is not None:
                    self.log[-1][1].update(step_log)

                # Log scale
                if self.mix_precision_dtype == torch.float16:
                    if self.mix_precision_mode == "amp":
                        self.log[-1][1]["scale"] = self.scaler.get_scale()
                    elif self.mix_precision_mode == "inflat_all":
                        self.log[-1][1]["log_scale"] = self.log_scale

                # Save log
                if self.step % self.i_log == 0:
                    self.save_logs()

                # Save checkpoint
                if self.step % self.i_save == 0:
                    self.save()

            # Optional trainer-specific validation hook.  The hook itself is
            # responsible for any distributed barriers it needs; BasicTrainer
            # keeps this as a no-op for trainers that do not implement it.
            if hasattr(self, "maybe_run_validation"):
                self.maybe_run_validation()

            # Check abort
            self.check_abort()

        # self.snapshot(suffix='final', batch_size=self.snapshot_batch_size)

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            self.writer.close()
            print("Training finished.")

    def profile(self, wait=2, warmup=3, active=5):
        """
        Profile the training loop.
        """
        with torch.profiler.profile(
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                os.path.join(self.output_dir, "profile")
            ),
            profile_memory=True,
            with_stack=True,
        ) as prof:
            for _ in range(wait + warmup + active):
                self.run_step()
                prof.step()
