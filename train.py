"""Single-node torchrun training; online depth is loaded in each rank."""

import argparse
import json
import os
from pathlib import Path
import random

from runtime import ROOT, load_config, build_models, configure_threads
import numpy as np
import torch
import torch.distributed as dist
from trellis2 import datasets, trainers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/4k.json")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-step", type=int)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    configure_threads()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl")
    random.seed(rank)
    np.random.seed(rank)
    torch.manual_seed(rank)
    config = load_config(args.config)
    dataset_args = dict(config["dataset"]["args"])
    dataset_type = config["dataset"]["name"]
    root_type = {
        "FrustumDepth2VoxelDataset": "dl3dv_selected",
        "FrustumDepth2Voxel2KDataset": "dl3dv_selected_2k",
        "FrustumDepth2Voxel4KDataset": "dl3dv_selected_4k",
    }[dataset_type]
    dataset_args["root_dataset_types"] = [root_type] * len(args.data)
    dataset = getattr(datasets, dataset_type)(args.data, **dataset_args)
    model_dict = build_models(config)
    trainer_args = dict(config["trainer"]["args"])
    trainer_args.update(config["fgmodel"])
    trainer_args.update(config.get("render", {}))
    if args.max_steps is not None:
        trainer_args["max_steps"] = args.max_steps
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    try:
        trainer = getattr(trainers, config["trainer"]["name"])(
            model_dict,
            dataset,
            **trainer_args,
            output_dir=str(args.output),
            load_dir=str(args.output) if args.resume_step is not None else None,
            step=args.resume_step,
            finetune_ckpt=None,
        )
        trainer.run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
