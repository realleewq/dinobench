#!/usr/bin/env python3
"""Evaluate a trained DINOv3 segmentation checkpoint on a held-out split.

Mirrors ``train.py``'s inference 口径 exactly: loads a Lightning checkpoint
(``network.`` prefix stripped, strict ``load_state_dict``), rebuilds the model
via :func:`utils.model.build_model`, runs full-resolution inference with the
same validation transform used during training (``BaseAugmentaion`` raw-pixel
normalization, ``max_pixel_value=1``) and accumulates a single dataset-wide
confusion matrix. It then writes a CSV of accuracy metrics and can render a
fixed set of random samples as ``RGB | GT | Pred | Blend`` montages.

The split layout matches a train/valid split from ``train.py``::

    <data-root>/
    ├── images/   (suffix auto-detected, same as train.py)
    └── masks/    (matching basenames)

Example::

    python eval.py \
        --ckpt outputs/run/checkpoints/last.ckpt \
        --decoder unet \
        --data-root /data/mydataset/valid \
        --out-csv eval/unet_valid.csv \
        --mean 74.0 79.6 76.0 --std 41.3 36.8 35.3 \
        --sample 10 --sample-out-dir eval/samples

The CSV holds one ``OVERALL`` row (pixel accuracy + macro precision/recall/F1/
mIoU) followed by one row per class (per-class P/R/F1/IoU + support). Macro
averages are taken over classes present in the ground truth, matching the
benchmark ``RESULTS.md`` convention and the ``ignore_index`` used in training
metrics.

``--mean/--std`` should be the TRAINING-set statistics so evaluation matches
training; when omitted they are recomputed from ``--data-root/images`` (logged).
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.augmentation import BaseAugmentaion  # noqa: E402
from utils.checkpoint import build_from_checkpoint  # noqa: E402
from utils.dataset import SegDataset  # noqa: E402
from utils.model import ADAPTER_DECODERS, ARCHITECTURES, DECODERS  # noqa: E402
from utils.stats import compute_mean_std  # noqa: E402

SUPPORTED_SUFFIXES = (".tif", ".tiff", ".jpeg", ".jpg", ".png", ".jp2", ".webp")
MAX_PIXEL_VALUE = 1.0
SIZE_MULTIPLE = 32
_MASK_PREVIEW = (0, 0, 0)  # ground-truth pixels that are ignored/out of range


def _fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _detect_suffix(images_dir: Path) -> str:
    candidates = sorted(p for p in images_dir.glob("*") if p.is_file())
    if not candidates:
        _fail(f"no images in {images_dir}")
    suffix = candidates[0].suffix
    if suffix.lower() not in SUPPORTED_SUFFIXES:
        _fail(
            f"unsupported image suffix {suffix!r} (from {candidates[0]}); expected "
            f"one of {', '.join(SUPPORTED_SUFFIXES)}"
        )
    return suffix


def _list_samples(data_root: Path) -> tuple[list[Path], list[Path], str]:
    images_dir = data_root / "images"
    masks_dir = data_root / "masks"
    for directory in (images_dir, masks_dir):
        if not directory.is_dir():
            _fail(f"missing directory: {directory}")
    suffix = _detect_suffix(images_dir)
    images = sorted(
        p for p in images_dir.glob("*") if p.is_file() and str(p).endswith(suffix)
    )
    if not images:
        _fail(f"no *{suffix} images in {images_dir}")
    masks = [masks_dir / image.with_suffix(suffix).name for image in images]
    missing = [str(m) for m in masks if not m.is_file()]
    if missing:
        _fail(f"missing {len(missing)} masks, first: {missing[0]}")
    return images, masks, suffix


# --------------------------------------------------------------------------- #
# Confusion matrix + metrics
# --------------------------------------------------------------------------- #
def _pred_from_logits(logits: torch.Tensor, num_classes: int) -> torch.Tensor:
    if num_classes == 1:
        if logits.shape[1] != 1:
            _fail(f"expected 1 logit channel for binary, got {logits.shape[1]}")
        return (torch.sigmoid(logits[:, 0]) > 0.5).long()
    if logits.shape[1] != num_classes:
        _fail(f"expected {num_classes} logit channels, got {logits.shape[1]}")
    return logits.argmax(dim=1)


def _accumulate_confusion(
    model: torch.nn.Module,
    loader: DataLoader,
    num_classes: int,
    ignore_index: int | None,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    """Dataset-wide ``[bins, bins]`` confusion matrix plus valid-pixel count.

    Returns the accumulated confusion and the number of samples processed, so
    the caller can log progress without re-iterating.
    """
    bins = 2 if num_classes == 1 else num_classes
    confusion = np.zeros((bins, bins), dtype=np.int64)
    autocast = (
        torch.autocast("cuda", dtype=torch.float16)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with autocast:
                logits = model(images)
            if tuple(logits.shape[-2:]) != tuple(masks.shape[-2:]):
                _fail(
                    f"logits size {tuple(logits.shape[-2:])} does not match mask size "
                    f"{tuple(masks.shape[-2:])}"
                )
            pred = _pred_from_logits(logits.float(), num_classes)
            confusion += _sample_confusion(masks.long(), pred, bins, ignore_index)
    return confusion, len(loader.dataset)


def _sample_confusion(
    target: torch.Tensor, pred: torch.Tensor, bins: int, ignore_index: int | None
) -> np.ndarray:
    valid = (target >= 0) & (target < bins)
    if ignore_index is not None:
        valid &= target != ignore_index
    flat = (target[valid] * bins + pred[valid]).cpu()
    return torch.bincount(flat, minlength=bins * bins).reshape(bins, bins).numpy()


def _metrics(confusion: np.ndarray, class_names: list[str]) -> tuple[dict, list[dict]]:
    """Return the OVERALL summary dict and a per-class list, macro over present classes."""
    bins = confusion.shape[0]
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    fp = predicted - tp
    fn = support - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)

    total = float(confusion.sum())
    present = support > 0
    if not present.any():
        _fail("no valid ground-truth pixels remain after ignore_index; nothing to score")
    overall = {
        "pixel_accuracy": float(tp.sum() / total) if total else 0.0,
        "precision": float(precision[present].mean()),
        "recall": float(recall[present].mean()),
        "f1": float(f1[present].mean()),
        "iou": float(iou[present].mean()),
        "support": total,
    }
    per_class = [
        {
            "name": class_names[index],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "iou": float(iou[index]),
            "support": int(support[index]),
            "predicted": int(predicted[index]),
        }
        for index in range(bins)
    ]
    return overall, per_class


def _default_class_names(num_classes: int) -> list[str]:
    if num_classes == 1:
        return ["background", "foreground"]
    return [f"class_{index}" for index in range(num_classes)]


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def _write_csv(
    path: Path, overall: dict, per_class: list[dict], header_meta: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["name", "kind", "pixel_accuracy", "precision", "recall", "f1", "iou", "support", "predicted"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "name": header_meta["split"],
                "kind": "OVERALL",
                "pixel_accuracy": f"{overall['pixel_accuracy']:.6f}",
                "precision": f"{overall['precision']:.6f}",
                "recall": f"{overall['recall']:.6f}",
                "f1": f"{overall['f1']:.6f}",
                "iou": f"{overall['iou']:.6f}",
                "support": int(overall["support"]),
                "predicted": "",
            }
        )
        for row in per_class:
            writer.writerow(
                {
                    "name": row["name"],
                    "kind": "class",
                    "pixel_accuracy": "",
                    "precision": f"{row['precision']:.6f}",
                    "recall": f"{row['recall']:.6f}",
                    "f1": f"{row['f1']:.6f}",
                    "iou": f"{row['iou']:.6f}",
                    "support": row["support"],
                    "predicted": row["predicted"],
                }
            )


# --------------------------------------------------------------------------- #
# Sample montages
# --------------------------------------------------------------------------- #
def _class_palette(bins: int) -> np.ndarray:
    """Deterministic RGB palette, one row per class index (0..bins-1)."""
    palette = np.zeros((bins, 3), dtype=np.uint8)
    for index in range(bins):
        hue = (index * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 0.92)
        palette[index] = (round(r * 255), round(g * 255), round(b * 255))
    return palette


def _denorm_to_uint8(image_chw: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    """Recover a displayable HxWx3 uint8 from a normalized ``(3,H,W)`` tensor (auto-stretched)."""
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    raw = (image_chw.detach().float().cpu() * std_t + mean_t)
    raw = raw.permute(1, 2, 0).numpy()
    lo, hi = float(raw.min()), float(raw.max())
    if hi <= lo:
        return np.zeros((*raw.shape[:2], 3), dtype=np.uint8)
    scaled = (raw - lo) / (hi - lo) * 255.0
    return scaled.astype(np.uint8)


def _colorize_classes(class_map: np.ndarray, palette: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Map a ``(H,W)`` class-index array to RGB; ``mask`` True pixels become the ignore color."""
    rgb = palette[class_map]
    if mask is not None:
        rgb = rgb.copy()
        rgb[mask] = _MASK_PREVIEW
    return rgb.astype(np.uint8)


def _montage(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray, blend: np.ndarray) -> np.ndarray:
    div = np.full((rgb.shape[0], 2, 3), 255, dtype=np.uint8)
    return np.concatenate([rgb, div, gt, div, pred, div, blend], axis=1)


def _save_samples(
    model: torch.nn.Module,
    dataset: SegDataset,
    indices: list[int],
    num_classes: int,
    ignore_index: int | None,
    mean: list[float],
    std: list[float],
    out_dir: Path,
    device: torch.device,
) -> list[Path]:
    bins = 2 if num_classes == 1 else num_classes
    palette = _class_palette(bins)
    out_dir.mkdir(parents=True, exist_ok=True)
    autocast = (
        torch.autocast("cuda", dtype=torch.float16)
        if device.type == "cuda"
        else nullcontext()
    )
    written: list[Path] = []
    for index in indices:
        sample = dataset[index]
        image = sample["image"].unsqueeze(0).to(device)
        target = sample["mask"].to(device).long()
        with torch.no_grad(), autocast:
            logits = model(image)
        pred = _pred_from_logits(logits.float(), num_classes)[0]
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()

        rgb = _denorm_to_uint8(sample["image"], mean, std)
        gt_ignore = (target_np < 0) | (target_np >= bins)
        if ignore_index is not None:
            gt_ignore |= target_np == ignore_index
        gt = _colorize_classes(np.clip(target_np, 0, bins - 1), palette, gt_ignore)
        pred_color = _colorize_classes(pred_np, palette, None)
        blend = (0.5 * rgb + 0.5 * pred_color).astype(np.uint8)

        name = Path(sample["path"][0]).stem
        dest = out_dir / f"{name}.montage.png"
        Image.fromarray(_montage(rgb, gt, pred_color, blend)).save(dest)
        written.append(dest)
    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a DINOv3 segmentation checkpoint and export metrics CSV + sample PNGs.",
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Lightning checkpoint (last.ckpt / best)")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="评估 split 目录，需含 images/ 与 masks/（同名），结构与训练 split 一致")
    parser.add_argument("--decoder", choices=tuple(DECODERS), required=True, help="训练时使用的解码器")
    parser.add_argument("--arch", choices=ARCHITECTURES, default="vitl16_sat")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="类别数；默认从 checkpoint 的 hyper_parameters.classes 读取")
    parser.add_argument("--ignore-index", type=int, default=None,
                        help="从指标中排除的 mask 值；默认从 checkpoint 的 hyper_parameters.ignore_index 读取")
    parser.add_argument("--class-names", nargs="+", default=None, help="类别名（默认按 num-classes 生成）")
    parser.add_argument("--weights", type=Path, default=None,
                        help="构建 backbone 的本地 ViT 权重（checkpoint 会完整覆盖所有参数）")
    parser.add_argument("--mean", type=float, nargs=3, default=None, help="归一化 mean（原始像素值）；建议用训练集统计")
    parser.add_argument("--std", type=float, nargs=3, default=None, help="归一化 std（原始像素值）；建议用训练集统计")
    parser.add_argument("--out-csv", type=Path, required=True, help="总体+每类精度指标 CSV 路径")
    parser.add_argument("--sample", type=int, default=0, help="随机导出四联图的张数（0 表示不导出）")
    parser.add_argument("--sample-out-dir", type=Path, default=None,
                        help="样例图输出目录（默认与 CSV 同级的 <csv-stem>_samples/）")
    parser.add_argument("--seed", type=int, default=0, help="随机采样种子")
    parser.add_argument("--split-name", default=None, help="CSV OVERALL 行记录的 split 名（默认取 data-root 目录名）")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="默认 cuda:0（可用时）否则 cpu")
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.num_workers < 0:
        parser.error(f"--num-workers must be >= 0, got {args.num_workers}")
    if args.sample < 0:
        parser.error(f"--sample must be >= 0, got {args.sample}")
    if args.num_classes is not None and args.num_classes < 1:
        parser.error(f"--num-classes must be >= 1, got {args.num_classes}")
    if (args.mean is None) != (args.std is None):
        parser.error("--mean and --std must be provided together")
    if args.std is not None and any(value <= 0 for value in args.std):
        parser.error(f"--std values must be positive, got {args.std}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    device_str = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    if args.decoder in ADAPTER_DECODERS and device.type != "cuda":
        _fail(
            f"decoder {args.decoder!r} uses DINOv3_Adapter, which hardcodes "
            "autocast('cuda'); evaluation must run on a GPU."
        )
    if not args.ckpt.is_file():
        _fail(f"checkpoint not found: {args.ckpt}")

    images, masks, suffix = _list_samples(args.data_root)

    try:
        model, num_classes, hparams = build_from_checkpoint(
            args.ckpt, arch=args.arch, decoder=args.decoder,
            num_classes=args.num_classes, weights=args.weights,
        )
    except ValueError as exc:
        _fail(str(exc))

    ignore_index = hparams.get("ignore_index") if args.ignore_index is None else args.ignore_index

    if args.class_names is not None:
        bins = 2 if num_classes == 1 else num_classes
        if len(args.class_names) != bins:
            _fail(f"--class-names has {len(args.class_names)} entries, expected {bins}")
        class_names = list(args.class_names)
    else:
        class_names = _default_class_names(num_classes)

    if args.mean is not None:
        mean, std = [float(v) for v in args.mean], [float(v) for v in args.std]
        stats_source = "CLI"
    else:
        mean, std = compute_mean_std(args.data_root / "images", suffixes=(suffix.lower(),))
        if len(mean) != 3:
            _fail(f"expected 3-band images, but {args.data_root / 'images'} has {len(mean)} bands")
        mean, std = [float(v) for v in mean], [float(v) for v in std]
        stats_source = "eval-set stats (pass --mean/--std from the TRAIN split to match training)"

    transform = BaseAugmentaion()(mean=mean, std=std, mode="val", max_pixel_value=MAX_PIXEL_VALUE)
    dataset = SegDataset(
        {"valid": {"images": images, "masks": masks}},
        transform,
        mode="valid",
        task="binary" if num_classes == 1 else "multiclass",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = model.to(device)

    confusion, num_images = _accumulate_confusion(model, loader, num_classes, ignore_index, device)
    overall, per_class = _metrics(confusion, class_names)
    split_name = args.split_name or args.data_root.name

    _write_csv(
        args.out_csv,
        overall,
        per_class,
        {"split": split_name},
    )

    print(
        f"[{args.decoder}] {split_name}: images={num_images} "
        f"pixel_acc={overall['pixel_accuracy']:.4f} mIoU={overall['iou']:.4f} "
        f"mF1={overall['f1']:.4f}"
    )
    for row in per_class:
        print(
            f"  {row['name']}: P={row['precision']:.4f} R={row['recall']:.4f} "
            f"F1={row['f1']:.4f} IoU={row['iou']:.4f} support={row['support']}"
        )
    print(f"normalization ({stats_source}): mean={[round(v, 6) for v in mean]}, std={[round(v, 6) for v in std]}")
    print(f"metrics -> {args.out_csv}")

    if args.sample > 0:
        count = min(args.sample, num_images)
        rng = np.random.default_rng(args.seed)
        indices = sorted(int(i) for i in rng.choice(num_images, size=count, replace=False))
        sample_dir = args.sample_out_dir or (args.out_csv.parent / f"{args.out_csv.stem}_samples")
        written = _save_samples(
            model, dataset, indices, num_classes, ignore_index, mean, std, Path(sample_dir), device
        )
        print(f"samples -> {len(written)} montages (RGB | GT | Pred | Blend) under {sample_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
