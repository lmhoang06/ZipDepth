"""
Training script for ZipDepth — monocular depth estimation.

Usage:
    # Single GPU
    python scripts/train.py --config configs/default.json
    # Multi-GPU (2 GPUs)
    torchrun --nproc_per_node=2 scripts/train.py --config configs/default.json
    # Resume from checkpoint
    python scripts/train.py --config configs/default.json --data-root /path/to/data --resume checkpoints/epoch_3.pth

    # Warm restart (reset optimizer and scheduler)
    python scripts/train.py --config configs/default.json --data-root /path/to/data --resume checkpoints/epoch_3.pth --reset-optimizer

    # Differential LR for new layers (architecture change)
    python scripts/train.py --config configs/default.json --data-root /path/to/data --resume checkpoints/epoch_3.pth --new-layers convex_up
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import json
import math
import argparse
import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from zipdepth.model.architecture import create_model
from zipdepth.data.dataset import LargeScaleDepthDataset, BalancedDomainSampler
from zipdepth.data.streaming_dataset import (
    get_supported_mds_shuffle_algos,
    get_supported_mds_batching_methods,
    get_supported_mds_partition_algos,
    get_supported_mds_sampling_methods,
)
from zipdepth.data.transforms import get_train_transforms
from zipdepth.training.trainer import ZipDepthTrainer
from zipdepth.training.distributed import (
    setup_distributed, cleanup_distributed, barrier, print_main,
    WorkerDistributedSampler, worker_init_fn, fix_state_dict_prefix,
)


# ============================================================================
# MAIN
# ============================================================================

def load_config(config_path: str) -> dict:
    if config_path is None:
        return {}
    p = Path(config_path)
    if not p.exists():
        print(f"[Warning] Config not found: {config_path}")
        return {}
    with open(p) as f:
        if p.suffix.lower() in ('.yaml', '.yml'):
            import yaml
            return yaml.safe_load(f) or {}
        return json.load(f)


def merge_config_args(cfg: dict, args: argparse.Namespace) -> argparse.Namespace:
    """JSON config values fill in missing CLI args. CLI always wins."""
    defaults = {
        'model_variant':       cfg.get('model', {}).get('variant', 'base'),
        'upsample_unfold':     cfg.get('model', {}).get('upsample_unfold', True),
        'pretrained':          cfg.get('model', {}).get('pretrained', False),
        'context_mode':        cfg.get('model', {}).get('context_mode', 'inline'),
        'loss_type':           cfg.get('loss', {}).get('type', 'original'),
        'alpha_ssi':           cfg.get('loss', {}).get('alpha_ssi', 1.0),
        'alpha_grad':          cfg.get('loss', {}).get('alpha_grad', 2.0),
        'alpha_hdn':           cfg.get('loss', {}).get('alpha_hdn', 1.0),
        'alpha_normal':        cfg.get('loss', {}).get('alpha_normal', 0.5),
        'trim_ratio':          cfg.get('loss', {}).get('trim_ratio', 0.10),
        'hdn_mode':            cfg.get('loss', {}).get('hdn_mode', 'dp'),
        'hdn_segments':        cfg.get('loss', {}).get('hdn_segments', (2, 4)),
        'normal_beta':         cfg.get('loss', {}).get('normal_beta', 1.0),

        'height':              cfg.get('data', {}).get('height', 512),
        'width':               cfg.get('data', {}).get('width', 512),
        'color_jitter_p':      cfg.get('data', {}).get('color_jitter_p', 0.8),
        'data_format':         cfg.get('data', {}).get('format', 'auto'),
        'index_file':          cfg.get('data', {}).get('index_file', 'data/indexes/dataset_index.json'),
        'mds_dirs':            cfg.get('data', {}).get('mds_dirs', None),
        'streams_config':      cfg.get('data', {}).get('streams_config', None),
        'cache_limit':         cfg.get('data', {}).get('cache_limit', None),
        'shuffle_algo':        cfg.get('data', {}).get('shuffle_algo', None),
        'shuffle_block_size':  cfg.get('data', {}).get('shuffle_block_size', None),
        'shuffle_seed':        cfg.get('data', {}).get('shuffle_seed', None),
        'batching_method':     cfg.get('data', {}).get('batching_method', None),
        'sampling_method':     cfg.get('data', {}).get('sampling_method', None),
        'sampling_granularity':cfg.get('data', {}).get('sampling_granularity', None),
        'partition_algo':      cfg.get('data', {}).get('partition_algo', None),
        'epoch_size':          cfg.get('data', {}).get('epoch_size', None),
        'predownload':         cfg.get('data', {}).get('predownload', None),
        'prefetch_factor':     cfg.get('data', {}).get('prefetch_factor', 3),
        'num_canonical_nodes': cfg.get('data', {}).get('num_canonical_nodes', None),
        'download_retry':      cfg.get('data', {}).get('download_retry', None),
        'download_timeout':    cfg.get('data', {}).get('download_timeout', None),
        'validate_hash':       cfg.get('data', {}).get('validate_hash', None),
        'keep_zip':            cfg.get('data', {}).get('keep_zip', None),
        'allow_unsafe_types':  cfg.get('data', {}).get('allow_unsafe_types', None),
        'replication':         cfg.get('data', {}).get('replication', None),
        'mds_split':           cfg.get('data', {}).get('split', None),
        'mds_kwargs':          cfg.get('data', {}).get('mds_kwargs', None),
        'domains':             cfg.get('data', {}).get('domains', None),
        'max_train_samples':   cfg.get('data', {}).get('max_samples', None),
        'balanced_sampling':   cfg.get('data', {}).get('balanced_sampling', False),
        'balance_temperature': cfg.get('data', {}).get('balance_temperature', 0.2),
        'epochs':              cfg.get('training', {}).get('epochs', 50),
        'batch_size':          cfg.get('training', {}).get('batch_size', 16),
        'num_workers':         cfg.get('training', {}).get('num_workers', 4),
        'grad_accum_steps':    cfg.get('training', {}).get('grad_accum_steps', 1),
        'save_dir':            cfg.get('training', {}).get('save_dir', './checkpoints'),
        'save_every_steps':    cfg.get('training', {}).get('save_every_steps', 0),
        'max_step_checkpoints':cfg.get('training', {}).get('max_step_checkpoints', 5),
        'max_steps':           cfg.get('training', {}).get('max_steps', 0),
        'lr':                  cfg.get('optimizer', {}).get('lr', 5e-4),
        'backbone_lr_scale':   cfg.get('optimizer', {}).get('backbone_lr_scale', 1.0),
        'weight_decay':        cfg.get('optimizer', {}).get('weight_decay', 0.01),
        'scale_lr':            cfg.get('optimizer', {}).get('scale_lr_with_gpus', False),
        'amp':                 cfg.get('amp', {}).get('enabled', True),
        'amp_dtype':           cfg.get('amp', {}).get('dtype', 'bfloat16'),
        'wandb':               cfg.get('logging', {}).get('wandb', False),
        'profile':             cfg.get('profiler', {}).get('enabled', False),
        'profile_dir':         cfg.get('profiler', {}).get('dir', './log/profiler'),
        'profile_wait':        cfg.get('profiler', {}).get('wait', 2),
        'profile_warmup':      cfg.get('profiler', {}).get('warmup', 2),
        'profile_active':      cfg.get('profiler', {}).get('active', 5),
        'profile_repeat':      cfg.get('profiler', {}).get('repeat', 1),
    }
    for key, value in defaults.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    if hasattr(args, 'hdn_segments') and isinstance(args.hdn_segments, str):
        args.hdn_segments = tuple(int(x.strip()) for x in args.hdn_segments.split(',') if x.strip())
    if hasattr(args, 'mds_kwargs') and isinstance(args.mds_kwargs, str):
        args.mds_kwargs = json.loads(args.mds_kwargs)
    return args


def main(args):
    rank, world_size, local_rank, is_distributed = setup_distributed()
    is_main = (rank == 0)

    cfg = load_config(args.config)
    args = merge_config_args(cfg, args)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Prevent CPU over-subscription across processes on 4-vCPU environments (e.g. Kaggle)
    cpu_cores = os.cpu_count() or 4
    threads_per_proc = max(1, cpu_cores // max(1, world_size))
    torch.set_num_threads(threads_per_proc)

    args.save_dir = args.save_dir.format(
        variant=args.model_variant,
        height=args.height,
        width=args.width,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    if is_distributed:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print_main(f"\n{'='*80}", rank)
    print_main(f"ZipDepth Training  |  {world_size} GPU(s)  |  {device}", rank)
    print_main(f"{'='*80}", rank)

    # ========================================================================
    # SAVE EFFECTIVE CONFIG
    # ========================================================================
    if is_main:
        import time
        os.makedirs(args.save_dir, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        effective_cfg = {k: v for k, v in vars(args).items() if not k.startswith('_')}
        cfg_out = os.path.join(args.save_dir, f'config_{ts}.json')
        with open(cfg_out, 'w') as f:
            json.dump(effective_cfg, f, indent=2, default=str)
        print(f"[Config] Saved effective config -> {cfg_out}")

    # ========================================================================
    # MODEL
    # ========================================================================
    print_main("\nCreating model...", rank)
    model = create_model(
        variant=args.model_variant,
        upsample_unfold=args.upsample_unfold,
        pretrained=args.pretrained,
        context_mode=args.context_mode,
    )
    if is_main:
        model.print_model_summary()
    model = model.to(device)

    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    # ========================================================================
    # DATASET
    # ========================================================================
    print_main("\nLoading training dataset...", rank)
    train_transforms = get_train_transforms(
        height=args.height,
        width=args.width,
        color_jitter_p=args.color_jitter_p,
    )

    use_mds = (args.data_format == 'mds') or (
        args.data_format == 'auto' and (args.mds_dirs is not None or args.streams_config is not None)
    )

    if use_mds:
        from zipdepth.data import create_mds_dataloader
        sources = args.streams_config if args.streams_config is not None else args.mds_dirs
        print_main(f"Using MosaicML Streaming data sources: {sources}", rank)
        loader_kwargs = {
            "sources": sources,
            "height": args.height,
            "width": args.width,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "shuffle": True,
            "cache_limit": args.cache_limit,
            "pin_memory": True,
            "drop_last": True,
            "persistent_workers": (args.num_workers > 0),
            "prefetch_factor": getattr(args, 'prefetch_factor', 3) if args.num_workers > 0 else None,
            "transform": train_transforms,
            "channels_first": False,
        }
        if isinstance(getattr(args, 'mds_kwargs', None), dict):
            loader_kwargs.update(args.mds_kwargs)
        mds_opt_map = (
            ("shuffle_algo", "shuffle_algo"),
            ("shuffle_block_size", "shuffle_block_size"),
            ("shuffle_seed", "shuffle_seed"),
            ("batching_method", "batching_method"),
            ("sampling_method", "sampling_method"),
            ("sampling_granularity", "sampling_granularity"),
            ("partition_algo", "partition_algo"),
            ("epoch_size", "epoch_size"),
            ("predownload", "predownload"),
            ("num_canonical_nodes", "num_canonical_nodes"),
            ("download_retry", "download_retry"),
            ("download_timeout", "download_timeout"),
            ("validate_hash", "validate_hash"),
            ("keep_zip", "keep_zip"),
            ("allow_unsafe_types", "allow_unsafe_types"),
            ("replication", "replication"),
            ("mds_split", "split"),
        )
        for arg_name, kw_name in mds_opt_map:
            val = getattr(args, arg_name, None)
            if val is not None:
                loader_kwargs[kw_name] = val
        train_loader, train_dataset = create_mds_dataloader(**loader_kwargs)
        train_sampler = None
    else:
        train_dataset = LargeScaleDepthDataset(
            index_file=args.index_file,
            domains=args.domains.split(',') if isinstance(args.domains, str) else args.domains,
            transform=train_transforms,
            max_samples=args.max_train_samples,
            channels_first=False,
        )

        if args.balanced_sampling:
            train_sampler = BalancedDomainSampler(
                dataset=train_dataset,
                num_samples=len(train_dataset),
                temperature=args.balance_temperature,
                rank=rank,
                world_size=world_size,
            )
        elif is_distributed:
            train_sampler = WorkerDistributedSampler(
                train_dataset, num_replicas=world_size, rank=rank,
                shuffle=True, drop_last=True,
            )
        else:
            train_sampler = None

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=1 if args.num_workers > 0 else None,
            worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        )

    # ========================================================================
    # OPTIMIZER & SCHEDULER
    # ========================================================================
    raw_model = model.module if is_distributed else model
    base_lr = args.lr
    actual_lr = base_lr * math.sqrt(world_size) if (is_distributed and args.scale_lr) else base_lr

    def _build_adamw(lr_val):
        scale = float(getattr(args, 'backbone_lr_scale', 1.0) or 1.0)
        if scale != 1.0:
            bb_params, other_params = [], []
            for name, p in raw_model.named_parameters():
                if not p.requires_grad:
                    continue
                if name.startswith('encoder.backbone.'):
                    bb_params.append(p)
                else:
                    other_params.append(p)
            if bb_params:
                groups = [
                    {'params': bb_params, 'lr': lr_val * scale},
                    {'params': other_params, 'lr': lr_val},
                ]
                return optim.AdamW(groups, weight_decay=args.weight_decay), [lr_val * scale, lr_val]
        return optim.AdamW(raw_model.parameters(), lr=lr_val, weight_decay=args.weight_decay), lr_val

    optimizer, max_lr_cfg = _build_adamw(actual_lr)

    # steps_per_epoch counts optimizer updates (micro-batches / grad_accum_steps)
    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum_steps))
    max_steps = getattr(args, 'max_steps', 0) or 0
    if max_steps > 0:
        total_steps = max_steps
        args.epochs = max(args.epochs, math.ceil(max_steps / steps_per_epoch))
    else:
        # Include slight headroom (+50 steps) for streaming datasets where multi-stream DDP rounding can yield 1-2 extra batches
        total_steps = (steps_per_epoch * args.epochs) + 50

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr_cfg,
        total_steps=total_steps,
        pct_start=0.05,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1000.0,
    )

    # ========================================================================
    # LOGGING
    # ========================================================================
    writer = None
    if is_main and not args.wandb:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=os.path.join(args.save_dir, 'runs'))
        except Exception as e:
            print(f"[Warning] TensorBoard unavailable ({e}). Logging disabled.")

    # ========================================================================
    # TRAINER
    # ========================================================================
    trainer = ZipDepthTrainer(
        student=model,
        train_loader=train_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        use_amp=args.amp,
        log_wandb=args.wandb and is_main,
        writer=writer,
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
        use_profiler=args.profile,
        profile_dir=args.profile_dir,
        profile_wait=args.profile_wait,
        profile_warmup=args.profile_warmup,
        profile_active=args.profile_active,
        profile_repeat=args.profile_repeat,
        amp_dtype=args.amp_dtype,
        loss_type=args.loss_type,
        grad_accum_steps=args.grad_accum_steps,
        alpha_ssi=args.alpha_ssi,
        alpha_grad=args.alpha_grad,
        alpha_hdn=args.alpha_hdn,
        alpha_normal=args.alpha_normal,
        trim_ratio=args.trim_ratio,
        hdn_mode=args.hdn_mode,
        hdn_segments=args.hdn_segments,
        normal_beta=args.normal_beta,
    )

    # ========================================================================
    # PRINT CONFIG
    # ========================================================================
    print_main(f"\n{'='*80}", rank)
    print_main("TRAINING CONFIGURATION", rank)
    print_main(f"{'='*80}", rank)
    print_main(f"Model:           {args.model_variant}", rank)
    if args.loss_type == 'hdn':
        print_main(f"Loss:            HDN (SSI x{args.alpha_ssi} + HDN x{args.alpha_hdn} + Grad x{args.alpha_grad} + Norm x{args.alpha_normal}, trim={args.trim_ratio}, mode={args.hdn_mode})", rank)
    else:
        print_main(f"Loss:            Original (SSI x{args.alpha_ssi} + Grad x{args.alpha_grad})", rank)
    print_main(f"Input size:      {args.height}x{args.width}", rank)
    print_main(f"Samples:         {len(train_dataset):,}", rank)
    print_main(f"Batches/epoch:   {len(train_loader):,}", rank)
    print_main(f"Epochs:          {args.epochs}", rank)
    print_main(f"Batch/GPU:       {args.batch_size} x {args.grad_accum_steps} accum  (effective: {args.batch_size * args.grad_accum_steps * world_size})", rank)
    print_main(f"Updates/epoch:   {steps_per_epoch:,}", rank)
    if max_steps > 0:
        print_main(f"Max steps:       {max_steps:,}  (≈{max_steps/steps_per_epoch:.1f} epochs)", rank)
    print_main(f"LR:              {actual_lr:.2e}", rank)
    print_main(f"AMP:             {args.amp} ({args.amp_dtype})", rank)
    print_main(f"{'='*80}\n", rank)

    # ========================================================================
    # RESUME
    # ========================================================================
    start_epoch = 0

    if args.resume:
        print_main(f"Resuming from: {args.resume}", rank)

        if is_distributed:
            if rank == 0:
                ckpt = torch.load(args.resume, map_location='cpu')
            else:
                ckpt = None
            barrier()
            ckpt = [ckpt]
            dist.broadcast_object_list(ckpt, src=0)
            ckpt = ckpt[0]
            barrier()
        else:
            ckpt = torch.load(args.resume, map_location=device)

        last_epoch = ckpt.get('epoch', 0)
        trainer.global_step = ckpt.get('global_step', 0)
        state_dict = fix_state_dict_prefix(ckpt.get('model_state_dict', ckpt), is_distributed)

        if args.new_layers:
            new_layer_patterns = [p.strip() for p in args.new_layers.split(',')]
            model_state = model.state_dict()
            keys_mismatch = [k for k, v in state_dict.items()
                             if k in model_state and v.shape != model_state[k].shape]
            for k in keys_mismatch:
                if is_main:
                    print(f"  Shape mismatch, skipping: {k}")
                del state_dict[k]
            missing, _ = model.load_state_dict(state_dict, strict=False)
            if is_main and missing:
                modules = sorted(set('.'.join(k.split('.')[:-1]) for k in missing))
                print(f"\nNew layers (random init): {modules}")

            raw_model = model.module if is_distributed else model
            pretrained_params, new_params = [], []
            for name, param in raw_model.named_parameters():
                if not param.requires_grad:
                    continue
                if any(p in name for p in new_layer_patterns):
                    new_params.append(param)
                else:
                    pretrained_params.append(param)

            optimizer = optim.AdamW([
                {'params': pretrained_params, 'lr': base_lr * 0.1},
                {'params': new_params, 'lr': base_lr},
            ], weight_decay=args.weight_decay)

            start_epoch = 0
            trainer.global_step = 0
            total_steps = args.epochs * steps_per_epoch
            warmup_steps = min(1000, steps_per_epoch // 2)
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                [optim.lr_scheduler.LinearLR(optimizer, 0.1, 1.0, warmup_steps),
                 optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps - warmup_steps, base_lr * 0.01)],
                milestones=[warmup_steps],
            )
            trainer.optimizer = optimizer
            trainer.scheduler = scheduler
            print_main(f"Differential LR: pretrained @ {base_lr*0.1:.2e}, new layers @ {base_lr:.2e}", rank)

        elif args.reset_optimizer:
            model.load_state_dict(state_dict)
            start_epoch = 0
            trainer.global_step = 0
            optimizer, _ = _build_adamw(base_lr)
            total_steps = args.epochs * steps_per_epoch
            warmup_steps = max(10, min(1000, steps_per_epoch // 2))
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                [optim.lr_scheduler.LinearLR(optimizer, 0.1, 1.0, warmup_steps),
                 optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps - warmup_steps, base_lr * 0.01)],
                milestones=[warmup_steps],
            )
            trainer.optimizer = optimizer
            trainer.scheduler = scheduler
            print_main(f"Warm restart: LR={base_lr:.2e} (backbone_scale={args.backbone_lr_scale}), warmup={warmup_steps} steps", rank)

        else:
            # Standard resume: restore model, optimizer, and scheduler exactly.
            model.load_state_dict(state_dict)
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_epoch = trainer.global_step // steps_per_epoch
            scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=max_lr_cfg,
                total_steps=total_steps,
                pct_start=0.05,
                anneal_strategy='cos',
                div_factor=25.0,
                final_div_factor=1000.0,
            )
            if ckpt.get('scheduler_state_dict'):
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                print_main(f"  Scheduler state restored (last_epoch={scheduler.last_epoch})", rank)
            else:
                print_main(f"  [warn] No scheduler state in checkpoint — LR schedule reset.", rank)
            trainer.scheduler = scheduler
            print_main(f"Standard resume: epoch {start_epoch}, step {trainer.global_step}", rank)

        if is_distributed:
            barrier()

    # ========================================================================
    # TRAIN
    # ========================================================================
    try:
        trainer.train(
            num_epochs=args.epochs,
            save_dir=args.save_dir,
            start_epoch=start_epoch,
            save_every_steps=args.save_every_steps,
            max_step_checkpoints=args.max_step_checkpoints,
            max_steps=max_steps,
        )
    except KeyboardInterrupt:
        print_main("\nInterrupted.", rank)
    finally:
        if writer:
            writer.close()
        cleanup_distributed()
        print_main("Done.", rank)


# ============================================================================
# ARGS
# ============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ZipDepth')

    # Config
    parser.add_argument('--config', type=str, default='configs/default.json')

    # Model (override config)
    parser.add_argument('--model-variant', type=str, default=None,
                        choices=['small', 'base', 'large', 'giant', 'repvit_m0_9', 'repvit_m1_0'])
    parser.add_argument('--pretrained', action='store_true', default=None,
                        help='Load ImageNet pretrained backbone weights (supported for repvit_* variants)')
    parser.add_argument('--context-mode', type=str, default=None,
                        choices=['none', 'inline', 'post'],
                        help='ZipDepth S2/S3 custom context block placement for repvit_* variants')

    # Data
    parser.add_argument('--data-format', type=str, default=None,
                        choices=['classic', 'mds', 'auto'],
                        help='Data loader format: "classic" (.npy index) or "mds" (MosaicML Streaming)')
    parser.add_argument('--index-file', type=str, default=None)
    parser.add_argument('--mds-dirs', type=str, default=None,
                        help='Comma-separated paths or glob pattern to MDS shard directories (e.g. "/kaggle/input/ds1,/kaggle/input/ds2")')
    parser.add_argument('--streams-config', type=str, default=None,
                        help='Path to YAML or JSON streams configuration file for multi-dataset balancing')
    parser.add_argument('--cache-limit', type=str, default=None,
                        help='Local disk cache limit for streaming from remote buckets (e.g. "5gb")')
    parser.add_argument('--domains', type=str, default=None,
                        help='Comma-separated domain filter (e.g. "kitti,nyu")')
    parser.add_argument('--shuffle-algo', type=str, default=None,
                        choices=get_supported_mds_shuffle_algos(),
                        help='MosaicML shuffle algorithm (all installed algos supported; default: "naive" for local streams, "py1e" for remote streams)')
    parser.add_argument('--shuffle-block-size', type=int, default=None,
                        help='Block size for block-based MDS shuffling (py1e/py1br; default: 16384 when unspecified)')
    parser.add_argument('--shuffle-seed', type=int, default=None,
                        help='Base random seed for MosaicML Streaming shuffling (default: 9176)')
    parser.add_argument('--batching-method', type=str, default=None,
                        choices=get_supported_mds_batching_methods(),
                        help='MosaicML Streaming batching method (random, stratified, per_stream, device_per_stream)')
    parser.add_argument('--sampling-method', type=str, default=None,
                        choices=get_supported_mds_sampling_methods(),
                        help='MosaicML Streaming sampling method (balanced or fixed)')
    parser.add_argument('--sampling-granularity', type=int, default=None,
                        help='MosaicML Streaming sampling granularity (default: 1)')
    parser.add_argument('--partition-algo', type=str, default=None,
                        choices=get_supported_mds_partition_algos(),
                        help='MosaicML Streaming partition algorithm (relaxed or orig)')
    parser.add_argument('--epoch-size', type=str, default=None,
                        help='Override samples per epoch for MDS (int or shorthand e.g. "100k", "1m")')
    parser.add_argument('--predownload', type=int, default=None,
                        help='Number of samples to predownload ahead of execution (default: max(8*bs, 2000) for remote)')
    parser.add_argument('--prefetch-factor', type=int, default=None,
                        help='Number of batches loaded in advance per worker (default: 3)')
    parser.add_argument('--num-canonical-nodes', type=int, default=None,
                        help='Number of canonical nodes for MDS shuffle partitioning')
    parser.add_argument('--download-retry', type=int, default=None,
                        help='Number of download retries for remote MDS streams')
    parser.add_argument('--download-timeout', type=float, default=None,
                        help='Download timeout in seconds for remote MDS streams')
    parser.add_argument('--validate-hash', type=str, default=None,
                        help='Hash algorithm to validate downloaded MDS shards (e.g. "sha256")')
    parser.add_argument('--keep-zip', action='store_true', default=None,
                        help='Keep compressed MDS shard copies on disk after decompression')
    parser.add_argument('--allow-unsafe-types', action='store_true', default=None,
                        help='Allow unsafe pickle types when reading MDS shards')
    parser.add_argument('--replication', type=int, default=None,
                        help='Replication factor for MosaicML Streaming partitions')
    parser.add_argument('--mds-split', type=str, default=None,
                        help='Subdirectory split name for MDS datasets (e.g. "train")')
    parser.add_argument('--mds-kwargs', type=str, default=None,
                        help='Extra MosaicML StreamingDataset kwargs as a JSON object string (for future MDS options)')
    parser.add_argument('--max-train-samples', type=int, default=None)

    # Training (override config)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--grad-accum-steps', type=int, default=None,
                        help='Micro-batches per optimizer update (effective batch = batch_size * this)')
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--backbone-lr-scale', type=float, default=None,
                        help='LR multiplier for pretrained encoder.backbone (e.g. 0.25)')
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--save-dir', type=str, default=None)
    parser.add_argument('--save-every-steps', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=None,
                        help='Stop after this many gradient updates (overrides epoch count for scheduler too)')
    parser.add_argument('--height', type=int, default=None)
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--color-jitter-p', type=float, default=None,
                        help='Probability of applying ColorJitter in training transforms (default: 0.8)')

    # Loss (override config)
    parser.add_argument('--loss-type', type=str, default=None,
                        choices=['original', 'hdn'],
                        help='Loss function: "original" (ZipDepthLoss) or "hdn" (HDNDistillationLoss)')
    parser.add_argument('--alpha-ssi', type=float, default=None,
                        help='Weight for SSI loss component')
    parser.add_argument('--alpha-grad', type=float, default=None,
                        help='Weight for multi-scale gradient loss')
    parser.add_argument('--alpha-hdn', type=float, default=None,
                        help='Weight for Hybrid Depth Normalization loss (HDN)')
    parser.add_argument('--alpha-normal', type=float, default=None,
                        help='Weight for 2D disparity virtual surface normal loss')
    parser.add_argument('--trim-ratio', type=float, default=None,
                        help='Quantile trimming ratio (default: 0.10 drops top 10%% outliers)')
    parser.add_argument('--hdn-mode', type=str, default=None, choices=['dp', 'dr'],
                        help='HDN mode: "dp" (depth quantiles) or "dr" (uniform depth ranges)')
    parser.add_argument('--hdn-segments', type=str, default=None,
                        help='Comma-separated segment counts for HDN (e.g. "2,4")')
    parser.add_argument('--normal-beta', type=float, default=None,
                        help='Sensitivity factor for surface normals (default: 1.0)')

    # Resume
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--reset-optimizer', action='store_true',
                        help='Reset optimizer/scheduler on resume (warm restart)')
    parser.add_argument('--new-layers', type=str, default=None,
                        help='Comma-separated patterns for new layers (differential LR)')

    # Flags
    parser.add_argument('--amp', action='store_true', default=None)
    parser.add_argument('--amp-dtype', type=str, default=None,
                        choices=['bfloat16', 'float16'])
    parser.add_argument('--wandb', action='store_true', default=False)
    parser.add_argument('--scale-lr', action='store_true', default=False)
    parser.add_argument('--balanced-sampling', action='store_true', default=False)

    # Profiler
    parser.add_argument('--profile', action='store_true', default=False)
    parser.add_argument('--profile-dir', type=str, default=None)
    parser.add_argument('--profile-wait', type=int, default=None)
    parser.add_argument('--profile-warmup', type=int, default=None)
    parser.add_argument('--profile-active', type=int, default=None)
    parser.add_argument('--profile-repeat', type=int, default=None)

    args = parser.parse_args()
    main(args)
