"""Shared helpers for rebuilding a trained model from a Lightning checkpoint.

Used by the ``eval.py`` / ``rs_infer.py`` entry points: strip the ``network.``
prefix from the stored ``state_dict``, resolve ``num_classes`` from the
checkpoint's ``hyper_parameters`` (or validate a caller-provided value), and
strict-load everything into a freshly built :func:`utils.model.build_model`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
from torch import nn

from utils.model import build_model


def load_state_dict(ckpt: dict) -> dict:
    """``state_dict`` from a Lightning checkpoint, ``network.`` prefix stripped."""
    state_dict = ckpt.get("state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("checkpoint has no usable state_dict")
    if all(key.startswith("network.") for key in state_dict):
        prefix = len("network.")
        state_dict = {key[prefix:]: value for key, value in state_dict.items()}
    return state_dict


def build_from_checkpoint(
    ckpt_path: Union[str, Path],
    arch: str = "vitl16_sat",
    decoder: str = "unet",
    num_classes: Union[int, None] = None,
    weights: Union[str, Path, None] = None,
) -> tuple[nn.Module, int, dict]:
    """Rebuild and load a trained ``DINOv3SegNet`` from a Lightning checkpoint.

    ``num_classes=None`` takes the value from the checkpoint's
    ``hyper_parameters.classes``; a provided value must match it when present.

    Returns:
        ``(model, num_classes, hyper_parameters)``. The model is on CPU in
        eval mode; move it with ``.to(device)`` before inference (the adapter
        decoders require CUDA).
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {}) or {}

    if num_classes is None:
        if hparams.get("classes") is None:
            raise ValueError(
                "num_classes not given and checkpoint has no hyper_parameters.classes"
            )
        num_classes = int(hparams["classes"])
    elif hparams.get("classes") is not None and int(hparams["classes"]) != num_classes:
        raise ValueError(
            f"num_classes {num_classes} does not match the checkpoint's "
            f"hyper_parameters.classes {hparams['classes']}"
        )

    model = build_model(arch=arch, decoder=decoder, num_classes=num_classes, weights=weights)
    model.load_state_dict(load_state_dict(ckpt), strict=True)
    return model.eval(), num_classes, hparams
