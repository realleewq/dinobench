"""Train a DINOv3 backbone + decoder segmentation model with PyTorch Lightning.

Expected dataset layout (same as ``utils.dataset.SegDataset``)::

    <root>/
    ├── train/{images,masks}
    └── valid/{images,masks}

Images and masks share a name. The image suffix is taken from the first file
in ``train/images`` and must be one of ``.tif``, ``.tiff``, ``.jpeg``, ``.jpg``,
``.png``, ``.jp2``, ``.webp``; the valid split must use the same suffix. Image
H and W must be multiples of 32. Example::

    python train.py --data-root /data/mydataset --arch vitb16_lvd --decoder unet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as L
import rasterio as rio
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from utils.augmentation import BaseAugmentaion
from utils.dataset import SegDataset
from utils.lightning import SegModel
from utils.losses import CrossEntropyDiceLoss, DiceLoss, FocalLoss
from utils.model import ADAPTER_DECODERS, ARCHITECTURES, DECODERS, build_model
from utils.stats import compute_mean_std

_SUPPORTED_SUFFIXES = (".tif", ".tiff", ".jpeg", ".jpg", ".png", ".jp2", ".webp")
_SIZE_MULTIPLE = 32  # DINOv3_Adapter DWConv 要求 H、W 为 32 的倍数
_BAND_COUNT = 3  # DINOv3 ViT 输入为 3 通道


def _fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def _split_images(directory: Path, suffix: str) -> list[Path]:
    """Image files as ``SegDataset`` sees them (case-sensitive ``endswith``)."""
    return sorted(
        p for p in directory.glob("*") if p.is_file() and str(p).endswith(suffix)
    )


def preflight(args: argparse.Namespace, task: str) -> tuple[Path, str]:
    """Validate dataset layout and runtime constraints before building the model.

    The image suffix is taken from the first file in ``train/images`` and must
    be one of :data:`_SUPPORTED_SUFFIXES`; it applies to both splits. Returns
    the dataset root and that suffix.
    """
    root = Path(args.data_root).expanduser()
    train_images_dir = root / "train" / "images"
    train_masks_dir = root / "train" / "masks"
    valid_images_dir = root / "valid" / "images"
    valid_masks_dir = root / "valid" / "masks"
    for directory in (train_images_dir, train_masks_dir, valid_images_dir, valid_masks_dir):
        if not directory.is_dir():
            _fail(f"missing directory: {directory}")

    candidates = sorted(p for p in train_images_dir.glob("*") if p.is_file())
    if not candidates:
        _fail(f"no images in {train_images_dir}")
    suffix = candidates[0].suffix
    if suffix.lower() not in _SUPPORTED_SUFFIXES:
        _fail(
            f"unsupported image suffix {suffix!r} (from {candidates[0]}); expected "
            f"one of {', '.join(_SUPPORTED_SUFFIXES)}"
        )

    first_images = {}
    for split, images_dir, masks_dir in (
        ("train", train_images_dir, train_masks_dir),
        ("valid", valid_images_dir, valid_masks_dir),
    ):
        images = _split_images(images_dir, suffix)
        if not images:
            _fail(f"no *{suffix} images in {images_dir}")
        if not any(p.is_file() for p in masks_dir.glob(f"*{suffix}")):
            _fail(f"no *{suffix} masks in {masks_dir}")
        first_images[split] = images[0]

    image = first_images["train"]
    mask = image.parent.parent / "masks" / image.with_suffix(suffix).name
    if not mask.is_file():
        _fail(f"no mask for {image} (expected {mask})")

    with rio.open(image) as ds:
        width, height = ds.width, ds.height
    if width % _SIZE_MULTIPLE or height % _SIZE_MULTIPLE:
        _fail(
            f"{image} is {width}x{height}; width and height must be multiples of "
            f"{_SIZE_MULTIPLE} (the adapter's DWConv constraint)."
        )

    if task == "binary":
        with rio.open(mask) as ds:
            values = np.unique(ds.read())
        invalid = values[(values != 0) & (values != 1)]
        if invalid.size:
            _fail(
                f"binary mode expects mask values 0/1, but {mask} contains "
                f"{invalid[:10].tolist()}; remap the labels (0/255 will not work)."
            )

    if args.decoder in ADAPTER_DECODERS:
        if args.accelerator == "cpu":
            _fail(
                f"decoder {args.decoder!r} uses DINOv3_Adapter, which hardcodes "
                "autocast('cuda'); pass --accelerator gpu/auto, or use --decoder dpt on CPU."
            )
        if not torch.cuda.is_available():
            _fail(
                f"decoder {args.decoder!r} requires CUDA (DINOv3_Adapter hardcodes "
                "autocast('cuda')); no CUDA device is available. Use --decoder dpt on CPU."
            )
    return root, suffix


def build_transforms(mean, std):
    """Train and valid pipelines from :class:`utils.augmentation.BaseAugmentaion`."""
    augmentation = BaseAugmentaion()
    return (
        augmentation(mean=mean, std=std, mode="train",max_pixel_value=1),
        augmentation(mean=mean, std=std, mode="val",max_pixel_value=1),
    )


def build_loss(args: argparse.Namespace, task: str) -> torch.nn.Module:
    if args.loss == "dice":
        return DiceLoss(mode=task, ignore_index=args.ignore_index)
    if args.loss == "ce_dice":
        return CrossEntropyDiceLoss(mode=task, ignore_index=args.ignore_index)
    return FocalLoss(mode=task, gamma=args.gamma, ignore_index=args.ignore_index)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a DINOv3 backbone + decoder segmentation model.",
    )
    parser.add_argument("--data-root", required=True, type=Path,
                        help="数据集根目录：<root>/{train,valid}/{images,masks}")
    parser.add_argument("--arch", choices=ARCHITECTURES, default="vitl16_sat",
                        help="DINOv3 backbone（默认 vitl16_sat）")
    parser.add_argument("--decoder", choices=tuple(DECODERS), default="unet",
                        help="分割解码器（默认 unet）")
    parser.add_argument("--num-classes", type=int, default=2,
                        help="类别数；1 表示二分类（sigmoid），>=2 为多分类")
    parser.add_argument("--weights", type=Path, default=None,
                        help="可选本地 ViT 权重路径；默认使用 torch hub 缓存的预训练权重")
    parser.add_argument("--mean", type=float, nargs=3, default=None,
                        help="归一化 mean（原始像素值，3 个值）；默认由 compute_mean_std 统计 train/images")
    parser.add_argument("--std", type=float, nargs=3, default=None,
                        help="归一化 std（原始像素值，3 个值）；默认由 compute_mean_std 统计 train/images")
    parser.add_argument("--loss", choices=("dice", "focal", "ce_dice"), default="dice",
                        help="损失函数（默认 dice；ce_dice = 0.5*CE + 0.5*Dice）")
    parser.add_argument("--gamma", type=float, default=2.0, help="FocalLoss 的 gamma")
    parser.add_argument("--ignore-index", type=int, default=None,
                        help="损失中忽略的 mask 值（可选）")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW 学习率")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--accelerator", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--precision", default="16-mixed",
                        help="Lightning 精度，如 16-mixed / 32-true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="运行目录根（默认 outputs）")
    parser.add_argument("--run-name", default=None,
                        help="运行名（默认 {arch}_{decoder}_{时间戳}）")
    parser.add_argument("--resume", type=Path, default=None,
                        help="从指定 checkpoint 继续训练")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.num_classes < 1:
        parser.error(f"--num-classes must be >= 1, got {args.num_classes}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.max_epochs < 1:
        parser.error(f"--max-epochs must be >= 1, got {args.max_epochs}")
    if args.num_workers < 0:
        parser.error(f"--num-workers must be >= 0, got {args.num_workers}")
    if args.devices < 1:
        parser.error(f"--devices must be >= 1, got {args.devices}")
    if args.lr <= 0:
        parser.error(f"--lr must be positive, got {args.lr}")
    if (args.mean is None) != (args.std is None):
        parser.error("--mean and --std must be provided together")
    if args.std is not None and any(value <= 0 for value in args.std):
        parser.error(f"--std values must be positive, got {args.std}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.run_name is None:
        args.run_name = f"{args.arch}_{args.decoder}_{time.strftime('%Y%m%d_%H%M%S')}"
    task = "binary" if args.num_classes == 1 else "multiclass"

    L.seed_everything(args.seed, workers=True)
    root, image_suffix = preflight(args, task)

    if args.mean is not None:
        mean, std = args.mean, args.std
        source = "CLI"
    else:
        mean, std = compute_mean_std(
            root / "train" / "images", suffixes=(image_suffix.lower(),)
        )
        if len(mean) != _BAND_COUNT:
            _fail(
                f"expected {_BAND_COUNT}-band training images, but "
                f"{root / 'train' / 'images'} has {len(mean)} bands"
            )
        mean, std = [float(v) for v in mean], [float(v) for v in std]
        source = "dataset stats"
    print(
        f"Normalization ({source}, raw pixel values): "
        f"mean={[round(v, 6) for v in mean]}, "
        f"std={[round(v, 6) for v in std]}"
    )

    train_tf, valid_tf = build_transforms(mean, std)
    sample_suffix = (image_suffix, image_suffix)
    train_dataset = SegDataset(str(root), train_tf, "train", sample_suffix, task=task)
    valid_dataset = SegDataset(str(root), valid_tf, "valid", sample_suffix, task=task)

    use_cuda = args.accelerator != "cpu" and torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
    )

    run_dir = Path(args.output_dir).expanduser() / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")
    print(f"Samples: {len(train_dataset)} train / {len(valid_dataset)} valid")

    model = build_model(args.arch, args.decoder, args.num_classes, weights=args.weights)
    net = SegModel(
        model=model,
        classes=args.num_classes,
        lossfn=build_loss(args, task),
        lr=args.lr,
        ignore_index=args.ignore_index,
    )

    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        monitor="mIOU",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        accumulate_grad_batches=1,
        callbacks=[checkpoint],
        logger=CSVLogger(save_dir=str(run_dir)),
        default_root_dir=str(run_dir),
    )

    trainer.fit(
        net,
        train_dataloaders=train_loader,
        val_dataloaders=valid_loader,
        ckpt_path=str(args.resume) if args.resume is not None else None,
    )
    # Lightning 2.6 的 ModelCheckpoint(save_last=True) 只在最佳指标刷新时更新
    # last.ckpt，训练结束后这里显式保存一次，保证 last.ckpt 是最终 epoch。
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(checkpoints_dir / "last.ckpt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
