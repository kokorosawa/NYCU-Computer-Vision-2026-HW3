from __future__ import annotations

import argparse
import random
import time
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from coco_eval import evaluate_coco_mask_ap, outputs_to_coco_predictions
from dataset import (
    DLCVCellDataset,
    build_train_transforms,
    collate_fn,
    find_image_dirs,
    split_train_val,
)
from model import NUM_MODEL_CLASSES, count_parameters, get_instance_segmentation_model


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Mask R-CNN on DLCV HW3 data.")
    parser.add_argument("--train-dir", type=Path, default=Path("train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=("step", "cosine", "none"), default="cosine")
    parser.add_argument("--step-size", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--warmup-start-factor", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-classes", type=int, default=NUM_MODEL_CLASSES)
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--trainable-backbone-layers", type=int, default=3)
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--print-freq", type=int, default=20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--skip-nonfinite-loss", action="store_true")
    parser.add_argument("--best-metric", choices=("mask_ap", "loss"), default="mask_ap")
    parser.add_argument("--eval-score-thr", type=float, default=0.05)
    parser.add_argument("--eval-mask-thr", type=float, default=0.5)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--aug-flip-prob", type=float, default=0.5)
    parser.add_argument("--aug-rotate90-prob", type=float, default=0.5)
    parser.add_argument("--aug-color-jitter", type=float, default=0.1)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="dlcv-hw3")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    _seed_everything(args.seed)
    device = _resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples = find_image_dirs(args.train_dir)
    train_samples, val_samples = split_train_val(samples, args.val_ratio, args.seed)
    print(f"train samples: {len(train_samples)} | val samples: {len(val_samples)}")

    train_transforms = (
        None
        if args.no_aug
        else build_train_transforms(
            flip_prob=args.aug_flip_prob,
            rotate90_prob=args.aug_rotate90_prob,
            color_jitter=args.aug_color_jitter,
        )
    )
    train_dataset = DLCVCellDataset(
        samples=train_samples,
        transforms=train_transforms,
        resize_min_size=args.min_size,
        resize_max_size=args.max_size,
    )
    val_dataset = (
        DLCVCellDataset(
            samples=val_samples,
            resize_min_size=args.min_size,
            resize_max_size=args.max_size,
        )
        if val_samples
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        if val_dataset is not None
        else None
    )

    model = get_instance_segmentation_model(
        num_classes=args.num_classes,
        pretrained_backbone=not args.no_pretrained_backbone,
        trainable_backbone_layers=args.trainable_backbone_layers,
        min_size=args.min_size,
        max_size=args.max_size,
    ).to(device)
    trainable_params = count_parameters(model)
    print(f"trainable parameters: {trainable_params:,}")

    optimizer = _build_optimizer(model, args)
    lr_scheduler = _build_lr_scheduler(optimizer, args)

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    start_epoch = 0
    best_val_loss = float("inf")
    best_mask_ap = -float("inf")
    best_metric_value = _initial_best_metric(args.best_metric)

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        best_mask_ap = checkpoint.get("best_mask_ap", best_mask_ap)
        best_metric_value = checkpoint.get(
            "best_metric_value",
            best_mask_ap if args.best_metric == "mask_ap" else best_val_loss,
        )

    wandb_run = _init_wandb(args, trainable_params)
    try:
        for epoch in range(start_epoch, args.epochs):
            train_loss = train_one_epoch(
                model,
                optimizer,
                train_loader,
                device,
                epoch,
                scaler,
                args.print_freq,
                args.max_grad_norm,
                args.skip_nonfinite_loss,
            )

            val_loss = (
                evaluate_loss(model, val_loader, device)
                if val_loader is not None
                else train_loss
            )
            mask_metrics = (
                evaluate_mask_ap(
                    model,
                    val_loader,
                    device,
                    args.num_classes,
                    args.eval_score_thr,
                    args.eval_mask_thr,
                )
                if val_loader is not None
                else None
            )
            metric_name, metric_value = _current_checkpoint_metric(
                args.best_metric,
                val_loss,
                mask_metrics,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="The epoch parameter in `scheduler.step\\(\\)` was not necessary",
                    category=UserWarning,
                )
                lr_scheduler.step()

            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "best_val_loss": min(best_val_loss, val_loss),
                "best_mask_ap": max(
                    best_mask_ap,
                    mask_metrics["mask_ap"] if mask_metrics is not None else best_mask_ap,
                ),
                "best_metric": metric_name,
                "best_metric_value": (
                    metric_value
                    if _is_better_checkpoint(metric_value, best_metric_value, metric_name)
                    else best_metric_value
                ),
                "args": vars(args),
            }
            torch.save(checkpoint, args.output_dir / "last.pt")

            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                torch.save(checkpoint, args.output_dir / "best_loss.pt")

            if mask_metrics is not None and mask_metrics["mask_ap"] > best_mask_ap:
                best_mask_ap = mask_metrics["mask_ap"]

            if _is_better_checkpoint(metric_value, best_metric_value, metric_name):
                best_metric_value = metric_value
                torch.save(checkpoint, args.output_dir / "best.pt")

            current_lr = optimizer.param_groups[0]["lr"]
            mask_ap_text = (
                f" mask_ap={mask_metrics['mask_ap']:.4f}"
                if mask_metrics is not None
                else ""
            )
            print(
                f"epoch {epoch + 1}/{args.epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
                f"{mask_ap_text} best_{metric_name}={best_metric_value:.4f}"
                f" lr={current_lr:.6f}"
            )
            if wandb_run is not None:
                log_data = {
                    "epoch": epoch + 1,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "train/lr": current_lr,
                    "val/best_loss": best_val_loss,
                    f"val/best_{metric_name}": best_metric_value,
                }
                if mask_metrics is not None:
                    log_data.update(
                        {
                            "val/mask_ap": mask_metrics["mask_ap"],
                            "val/mask_ap50": mask_metrics["mask_ap50"],
                            "val/mask_ap75": mask_metrics["mask_ap75"],
                        }
                    )
                wandb_run.log(log_data)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    return 0


def train_one_epoch(
    model,
    optimizer,
    data_loader,
    device,
    epoch: int,
    scaler,
    print_freq: int = 20,
    max_grad_norm: float | None = None,
    skip_nonfinite_loss: bool = False,
) -> float:
    model.train()
    running_loss = 0.0
    valid_steps = 0
    started_at = time.time()

    for step, (images, targets) in enumerate(data_loader, start=1):
        images = [image.to(device) for image in images]
        targets = [_target_to_device(target, device) for target in targets]

        optimizer.zero_grad(set_to_none=True)
        autocast_device = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(autocast_device, enabled=scaler.is_enabled()):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(losses):
            loss_parts = {
                key: float(value.detach().cpu()) for key, value in loss_dict.items()
            }
            print(
                f"epoch {epoch + 1} step {step}/{len(data_loader)} "
                f"non-finite loss detected: {loss_parts}"
            )
            optimizer.zero_grad(set_to_none=True)
            if skip_nonfinite_loss:
                continue
            raise RuntimeError(
                "Non-finite loss encountered. "
                "Use --skip-nonfinite-loss to skip bad batches."
            )

        scaler.scale(losses).backward()
        if max_grad_norm is not None and max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(losses.detach().cpu())
        running_loss += loss_value
        valid_steps += 1

        if print_freq > 0 and step % print_freq == 0:
            elapsed = time.time() - started_at
            print(
                f"epoch {epoch + 1} step {step}/{len(data_loader)} "
                f"loss={loss_value:.4f} elapsed={elapsed:.1f}s"
            )

    return running_loss / max(valid_steps, 1)


def _batchnorm_modules():
    return (
        torch.nn.modules.batchnorm._BatchNorm,
        torch.nn.SyncBatchNorm,
    )


def evaluate_loss(model, data_loader, device) -> float:
    was_training = model.training
    model.train()
    for module in model.modules():
        if isinstance(module, _batchnorm_modules()):
            module.eval()

    running_loss = 0.0
    with torch.no_grad():
        for images, targets in data_loader:
            images = [image.to(device) for image in images]
            targets = [_target_to_device(target, device) for target in targets]
            loss_dict = model(images, targets)
            running_loss += float(sum(loss for loss in loss_dict.values()).cpu())

    model.train(was_training)
    return running_loss / max(len(data_loader), 1)


def evaluate_mask_ap(
    model,
    data_loader,
    device,
    num_classes: int,
    score_thr: float,
    mask_thr: float,
) -> dict[str, float]:
    was_training = model.training
    model.eval()

    targets_for_eval = []
    predictions = []
    with torch.no_grad():
        for images, targets in data_loader:
            images = [image.to(device) for image in images]
            outputs = model(images)
            image_ids = [_target_image_id(target) for target in targets]
            targets_for_eval.extend(_target_to_cpu(target) for target in targets)
            predictions.extend(
                outputs_to_coco_predictions(
                    outputs,
                    image_ids,
                    score_thr,
                    mask_thr,
                    num_classes,
                )
            )

    model.train(was_training)
    return evaluate_coco_mask_ap(targets_for_eval, predictions, num_classes)


def _target_to_device(target: dict, device):
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in target.items()
    }


def _target_to_cpu(target: dict):
    return {
        key: value.detach().cpu() if hasattr(value, "detach") else value
        for key, value in target.items()
    }


def _target_image_id(target: dict) -> int:
    image_id = target["image_id"]
    if isinstance(image_id, torch.Tensor):
        return int(image_id.flatten()[0].item())
    return int(image_id)


def _initial_best_metric(metric_name: str) -> float:
    return -float("inf") if metric_name == "mask_ap" else float("inf")


def _current_checkpoint_metric(
    requested_metric: str,
    val_loss: float,
    mask_metrics: dict[str, float] | None,
) -> tuple[str, float]:
    if requested_metric == "mask_ap" and mask_metrics is not None:
        return "mask_ap", mask_metrics["mask_ap"]
    return "loss", val_loss


def _is_better_checkpoint(current: float, best: float, metric_name: str) -> bool:
    if metric_name == "mask_ap":
        return current > best
    if metric_name == "loss":
        return current < best
    raise ValueError(f"Unsupported best metric: {metric_name}")


def _resolve_device(requested_device: str | None):
    if requested_device is not None:
        return torch.device(requested_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_wandb(args, trainable_params: int):
    if not args.wandb:
        return None
    import wandb

    run = wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        config=_wandb_config(args),
    )
    run.summary["trainable_parameters"] = trainable_params
    return run


def _wandb_config(args) -> dict:
    config = {}
    for key, value in vars(args).items():
        config[key] = str(value) if isinstance(value, Path) else value
    return config


def _build_optimizer(model, args):
    parameters = [param for param in model.parameters() if param.requires_grad]
    if args.optimizer == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def _build_lr_scheduler(optimizer, args):
    if args.scheduler == "step":
        main_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma,
        )
    elif args.scheduler == "cosine":
        warmup_epochs = max(0, args.warmup_epochs)
        cosine_epochs = max(1, args.epochs - warmup_epochs)
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=args.eta_min,
        )
    else:
        main_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda _: 1.0,
        )

    if args.warmup_epochs <= 0:
        return main_scheduler

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=args.warmup_start_factor,
        end_factor=1.0,
        total_iters=args.warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[args.warmup_epochs],
    )


if __name__ == "__main__":
    raise SystemExit(main())
