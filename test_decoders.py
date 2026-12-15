#!/usr/bin/env python3
"""Smoke test: do the segmentation decoders produce well-formed stride-4 logits?

Runs every decoder in ``decoders/`` on synthetic feature maps on CPU (no CUDA
required), checking the output shape/dtype/values and that gradients reach every
parameter. With ``--gpu`` it additionally runs them end to end on a frozen
``DINOv3_Adapter`` ViT-B backbone.

Run from the repository root::

    python test_decoders.py --cpu-only
    python test_decoders.py --gpu

Notes
-----
* ``DINOv3_Adapter.forward`` hardcodes ``torch.autocast("cuda", ...)``, so the
  end-to-end check requires a GPU; the CPU tests only feed synthetic features.
* The adapter's ``DWConv`` requires H and W to be multiples of 32.
* Backbone weights are read from the torch hub cache
  (``~/.cache/torch/hub/checkpoints/``), so the GPU check runs offline.
* The CPU tests run in train mode, so batch norm needs ``--batch-size >= 2``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoders import (  # noqa: E402
    DPTDecoder,
    DeepLabV3PlusDecoder,
    SegFormerDecoder,
    UNetDecoder,
    UNetPPDecoder,
    UPerNetDecoder,
)
from decoders.common import LEVEL_KEYS, LEVEL_STRIDES  # noqa: E402

#: Stride of every decoder's output, matching ``DINOv3_Adapter`` level "1".
OUTPUT_STRIDE = 4

EMBED_DIMS = (768, 1024)


def make_dict_features(
    embed_dim: int, batch_size: int, img_size: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """Synthetic stand-in for ``DINOv3_Adapter.forward`` output."""
    return {
        key: torch.randn(batch_size, embed_dim, img_size // stride, img_size // stride, device=device)
        for key, stride in LEVEL_STRIDES.items()
    }


def make_list_features(
    embed_dim: int, batch_size: int, img_size: int, device: torch.device
) -> list[torch.Tensor]:
    """Synthetic stand-in for four ``get_intermediate_layers`` maps (stride 16)."""
    size = img_size // 16
    return [torch.randn(batch_size, embed_dim, size, size, device=device) for _ in LEVEL_KEYS]


def decoder_cases(embed_dim: int, num_classes: int, *, variants: bool = False) -> list[tuple[str, torch.nn.Module, str]]:
    """Return ``(name, decoder, input kind)`` with default or non-default hyperparameters."""
    if variants:
        return [
            ("unet", UNetDecoder(embed_dim, num_classes, dims=(64, 32, 16, 8)), "dict"),
            ("unetpp", UNetPPDecoder(embed_dim, num_classes, decoder_channels=(128, 64, 32, 16)), "dict"),
            ("segformer", SegFormerDecoder(embed_dim, num_classes, hidden_dim=128, dropout=0.0), "dict"),
            (
                "deeplabv3plus",
                DeepLabV3PlusDecoder(
                    embed_dim,
                    num_classes,
                    aspp_channels=128,
                    low_level_channels=32,
                    atrous_rates=(2, 4, 6),
                    use_batchnorm=False,
                ),
                "dict",
            ),
            (
                "upernet",
                UPerNetDecoder(
                    embed_dim,
                    num_classes,
                    channels=128,
                    pool_bins=(1, 2),
                    dropout=0.0,
                    use_batchnorm=True,
                ),
                "dict",
            ),
            (
                "dpt",
                DPTDecoder(
                    embed_dim,
                    num_classes,
                    channels=128,
                    post_process_channels=[embed_dim // 16, embed_dim // 8, embed_dim // 4, embed_dim // 2],
                    use_batchnorm=True,
                ),
                "list",
            ),
        ]
    return [
        ("unet", UNetDecoder(embed_dim, num_classes), "dict"),
        ("unetpp", UNetPPDecoder(embed_dim, num_classes), "dict"),
        ("segformer", SegFormerDecoder(embed_dim, num_classes), "dict"),
        ("deeplabv3plus", DeepLabV3PlusDecoder(embed_dim, num_classes), "dict"),
        ("upernet", UPerNetDecoder(embed_dim, num_classes), "dict"),
        ("dpt", DPTDecoder(embed_dim, num_classes), "list"),
    ]


def check_logits(logits: torch.Tensor, *, name: str, batch_size: int, img_size: int, num_classes: int) -> list[str]:
    """Return a list of problems; empty means the logits are well formed."""
    problems: list[str] = []
    expected = (batch_size, num_classes, img_size // OUTPUT_STRIDE, img_size // OUTPUT_STRIDE)

    if tuple(logits.shape) != expected:
        problems.append(f"{name}: expected shape {expected}, got {tuple(logits.shape)}")
    if logits.dtype != torch.float32:
        problems.append(f"{name}: expected float32, got {logits.dtype}")
    if not torch.isfinite(logits).all():
        problems.append(f"{name}: contains inf/nan")
    if float(logits.detach().float().std()) == 0.0:
        problems.append(f"{name}: constant output (std == 0)")

    return problems


def check_grads(module: torch.nn.Module, name: str) -> list[str]:
    """Return a list of problems; empty means every parameter received a finite gradient."""
    problems: list[str] = []
    for param_name, param in module.named_parameters():
        if param.grad is None:
            problems.append(f"{name}.{param_name}: missing gradient")
        elif not torch.isfinite(param.grad).all():
            problems.append(f"{name}.{param_name}: non-finite gradient")
    return problems


def describe(results: list[tuple[str, torch.Tensor]]) -> str:
    header = f"{'decoder':<16}{'shape':<26}{'dtype':<10}{'mean':>12}{'std':>12}{'|max|':>12}"
    lines = [header, "-" * len(header)]
    for name, logits in results:
        x = logits.detach().float()
        lines.append(
            f"{name:<16}{str(tuple(logits.shape)):<26}{str(logits.dtype):<10}"
            f"{float(x.mean()):>12.5f}{float(x.std()):>12.5f}{float(x.abs().max()):>12.5f}"
        )
    return "\n".join(lines)


def run_cpu_tests(args: argparse.Namespace) -> list[str]:
    problems: list[str] = []
    device = torch.device("cpu")

    for embed_dim in EMBED_DIMS:
        for variants in (False, True):
            label = "non-default hyperparameters" if variants else "default hyperparameters"
            print(f"CPU synthetic features | embed_dim={embed_dim} | {label}")

            results = []
            for name, decoder, kind in decoder_cases(embed_dim, args.num_classes, variants=variants):
                if kind == "dict":
                    feats = make_dict_features(embed_dim, args.batch_size, args.img_size, device)
                else:
                    feats = make_list_features(embed_dim, args.batch_size, args.img_size, device)

                if variants:
                    # Shape-only check; eval mode keeps the variant runs cheap.
                    decoder.eval()
                    with torch.no_grad():
                        logits = decoder(feats)
                else:
                    decoder.train()
                    decoder.zero_grad(set_to_none=True)
                    logits = decoder(feats)
                    logits.square().mean().backward()
                    problems += check_grads(decoder, name)

                problems += check_logits(
                    logits,
                    name=name,
                    batch_size=args.batch_size,
                    img_size=args.img_size,
                    num_classes=args.num_classes,
                )
                results.append((name, logits))

            print(describe(results))
            print()

    return problems


def run_gpu_test(args: argparse.Namespace) -> list[str]:
    # Imported lazily so the CPU tests need nothing beyond torch.
    from dinov3.eval.segmentation.models import BackboneLayersSet, _get_backbone_out_indices
    from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
    from dinov3.hub.backbones import dinov3_vitb16

    problems: list[str] = []
    device = torch.device("cuda")
    img_size = args.gpu_img_size

    print(f"GPU end-to-end | vitb16 + DINOv3_Adapter | {args.batch_size} x 3 x {img_size} x {img_size}")
    backbone = dinov3_vitb16(pretrained=True, check_hash=True).to(device)
    backbone.eval()
    indices = _get_backbone_out_indices(backbone, BackboneLayersSet.FOUR_EVEN_INTERVALS)
    adapter = DINOv3_Adapter(backbone, interaction_indexes=indices).to(device)
    adapter.eval()
    embed_dim = backbone.embed_dim
    print(f"embed_dim: {embed_dim} | interaction_indexes: {indices}")

    images = torch.randn(args.batch_size, 3, img_size, img_size, device=device)
    with torch.no_grad():
        feats = adapter(images)
        vit_feats = backbone.get_intermediate_layers(
            images, n=indices, reshape=True, return_class_token=False, norm=True
        )

    expected_vit = (args.batch_size, embed_dim, img_size // backbone.patch_size, img_size // backbone.patch_size)
    for i, feat in enumerate(vit_feats):
        if tuple(feat.shape) != expected_vit:
            problems.append(f"vit layer {i}: expected shape {expected_vit}, got {tuple(feat.shape)}")

    results = []
    with torch.no_grad():
        for name, decoder, kind in decoder_cases(embed_dim, args.num_classes):
            decoder = decoder.to(device).eval()
            logits = decoder(feats if kind == "dict" else vit_feats)
            problems += check_logits(
                logits,
                name=name,
                batch_size=args.batch_size,
                img_size=img_size,
                num_classes=args.num_classes,
            )
            results.append((name, logits.cpu()))

    print(describe(results))
    print()
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu-only", action="store_true", help="run only the CPU synthetic tests (the default)")
    parser.add_argument("--gpu", action="store_true", help="also run the end-to-end GPU smoke test")
    parser.add_argument("--img-size", type=int, default=256, help="CPU synthetic input resolution (multiple of 32)")
    parser.add_argument("--gpu-img-size", type=int, default=128, help="GPU input resolution (multiple of 32)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-classes", type=int, default=19)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.img_size % 32 != 0:
        parser.error(f"--img-size must be a multiple of 32, got {args.img_size}")
    if args.gpu_img_size % 32 != 0:
        parser.error(f"--gpu-img-size must be a multiple of 32, got {args.gpu_img_size}")
    if args.batch_size < 2:
        parser.error(f"--batch-size must be >= 2 (train-mode batch norm), got {args.batch_size}")
    if args.gpu and args.cpu_only:
        parser.error("--gpu and --cpu-only are mutually exclusive")
    if args.gpu and not torch.cuda.is_available():
        parser.error("CUDA is not available; --gpu requires a GPU")

    torch.manual_seed(args.seed)

    problems = run_cpu_tests(args)
    if args.gpu:
        problems += run_gpu_test(args)
    elif args.cpu_only:
        print("Skipping the GPU smoke test (--cpu-only).\n")
    else:
        print("Skipping the GPU smoke test (pass --gpu to run it).\n")

    if problems:
        print(f"FAIL: {len(problems)} problem(s) found:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(f"PASS: all decoders returned (B, {args.num_classes}, H/4, W/4) float32 logits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
