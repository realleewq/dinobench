#!/usr/bin/env python3
"""Run a trained segmentation checkpoint on a large remote-sensing raster.

Slide-window inference wrapper around :func:`utils.inference.predict`: the
image is sliced into ``--winsize`` tiles with ``--overlap`` pixels of overlap,
each tile is predicted independently, and overlapping pixels are merged by
per-pixel maximum class probability (streaming best-label, so RAM does not
grow with the number of tiles). The output is a single-band uint8 class-index
raster that inherits the input's georeferencing; ``--out`` ending in
``.geojson`` is polygonized with ``gdal_polygonize`` instead.

Example::

    python rs_infer.py \
        --ckpt outputs/run/checkpoints/last.ckpt --decoder unet \
        --img /data/scene.tif --out /data/scene.pred.tif \
        --mean 74.0 79.6 76.0 --std 41.3 36.8 35.3 \
        --winsize 512 --overlap 64

``--mean/--std`` should be the TRAINING-set statistics so inference matches
training; when omitted they are computed from the input image itself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.checkpoint import build_from_checkpoint  # noqa: E402
from utils.inference import predict  # noqa: E402
from utils.model import ADAPTER_DECODERS, ARCHITECTURES, DECODERS  # noqa: E402

_SIZE_MULTIPLE = 32  # the model / adapter DWConv constraint on tile size


def _fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="分块推理大幅遥感影像，输出类别索引栅格（.tif）或矢量（.geojson）。",
    )
    parser.add_argument("--img", type=Path, required=True, help="输入大幅影像（GDAL 可读）")
    parser.add_argument("--out", type=Path, required=True,
                        help="输出路径；.tif 为单波段 uint8 类别索引（nodata=0），.geojson 走 gdal_polygonize")
    parser.add_argument("--ckpt", type=Path, required=True, help="Lightning checkpoint")
    parser.add_argument("--decoder", choices=tuple(DECODERS), required=True, help="训练时使用的解码器")
    parser.add_argument("--arch", choices=ARCHITECTURES, default="vitl16_sat")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="默认从 checkpoint 的 hyper_parameters.classes 读取")
    parser.add_argument("--weights", type=Path, default=None,
                        help="构建 backbone 的本地 ViT 权重（checkpoint 会完整覆盖）")
    parser.add_argument("--winsize", type=int, default=512,
                        help=f"切片尺寸，须为 {_SIZE_MULTIPLE} 的倍数且不大于影像宽高（默认 512）")
    parser.add_argument("--overlap", type=int, default=8,
                        help="相邻切片重叠像素，0 <= overlap < winsize（默认 8）")
    parser.add_argument("--mean", type=float, nargs=3, default=None,
                        help="归一化 mean（原始像素值）；建议用训练集统计，缺省对输入影像自行统计")
    parser.add_argument("--std", type=float, nargs=3, default=None, help="归一化 std（原始像素值）")
    parser.add_argument("--batch-size", type=int, default=4, help="每批切片数（默认 4）")
    parser.add_argument("--num-workers", type=int, default=4, help="切片读取进程数（默认 4）")
    args = parser.parse_args(argv)

    if args.winsize < _SIZE_MULTIPLE or args.winsize % _SIZE_MULTIPLE:
        parser.error(f"--winsize must be a positive multiple of {_SIZE_MULTIPLE}, got {args.winsize}")
    if not 0 <= args.overlap < args.winsize:
        parser.error(f"--overlap must satisfy 0 <= overlap < winsize ({args.winsize}), got {args.overlap}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.num_workers < 0:
        parser.error(f"--num-workers must be >= 0, got {args.num_workers}")
    if (args.mean is None) != (args.std is None):
        parser.error("--mean and --std must be provided together")
    if args.std is not None and any(value <= 0 for value in args.std):
        parser.error(f"--std values must be positive, got {args.std}")
    for path, label in ((args.img, "--img"), (args.ckpt, "--ckpt")):
        if not path.is_file():
            _fail(f"{label} not found: {path}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.decoder in ADAPTER_DECODERS and not torch.cuda.is_available():
        _fail(
            f"decoder {args.decoder!r} uses DINOv3_Adapter, which hardcodes "
            "autocast('cuda'); inference must run on a GPU (only --decoder dpt "
            "works on CPU)."
        )

    try:
        model, num_classes, _ = build_from_checkpoint(
            args.ckpt, arch=args.arch, decoder=args.decoder,
            num_classes=args.num_classes, weights=args.weights,
        )
    except ValueError as exc:
        _fail(str(exc))

    try:
        predict(
            img=args.img,
            outfile=args.out,
            lmodel=model,
            winsize=args.winsize,
            overlap=args.overlap,
            mean=args.mean,
            std=args.std,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    except ValueError as exc:
        _fail(str(exc))

    print(f"[{args.decoder}] {args.img} -> {args.out} "
          f"(winsize={args.winsize}, overlap={args.overlap}, classes={num_classes})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
