from pathlib import Path
from typing import Union

import torch
import torch.nn.functional as F
from torch import nn

from decoders import (
    DeepLabV3PlusDecoder,
    DPTDecoder,
    SegFormerDecoder,
    UNetDecoder,
    UNetPPDecoder,
    UPerNetDecoder,
)

#: Backbones whose pretrained weights are in the torch hub cache.
ARCHITECTURES = ("vitl16_sat", "vitb16_lvd")

#: Decoder name -> class. All decoders take ``(embed_dim, num_classes, **kwargs)``.
DECODERS = {
    "unet": UNetDecoder,
    "unetpp": UNetPPDecoder,
    "segformer": SegFormerDecoder,
    "deeplabv3plus": DeepLabV3PlusDecoder,
    "upernet": UPerNetDecoder,
    "dpt": DPTDecoder,
}

#: Decoders fed by the adapter's multi-scale dict. DPT instead consumes four
#: same-resolution maps from ``backbone.get_intermediate_layers``.
ADAPTER_DECODERS = ("unet", "unetpp", "segformer", "deeplabv3plus", "upernet")

# --------------------------------------------------------------------------- #
# DINOv3 + decoder
# --------------------------------------------------------------------------- #
def _replace_sync_bn(module: nn.Module) -> nn.Module:
    """Recursively replace ``nn.SyncBatchNorm`` with ``nn.BatchNorm2d`` in place.

    The adapter installs SyncBatchNorm, which needs an initialized process
    group; the swap makes single-GPU training work. Buffers and affine
    parameters are copied.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.SyncBatchNorm):
            bn = nn.BatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            bn.load_state_dict(child.state_dict())
            setattr(module, name, bn)
        else:
            _replace_sync_bn(child)
    return module


def _build_vit(arch: str, weights: Union[str, Path, None]) -> nn.Module:
    """Instantiate a DINOv3 ViT whose weights resolve to the local hub cache."""
    from dinov3.hub.backbones import Weights, dinov3_vitb16, dinov3_vitl16

    # check_hash only applies to the built-in Weights enums; a caller-supplied
    # path carries no known hash for the factory to verify against.
    use_local = weights is not None
    spec = str(Path(weights).expanduser().resolve()) if use_local else None

    if arch == "vitl16_sat":
        return dinov3_vitl16(weights=spec or Weights.SAT493M, check_hash=not use_local)
    return dinov3_vitb16(weights=spec or Weights.LVD1689M, check_hash=not use_local)


class DINOv3SegNet(nn.Module):
    """Frozen DINOv3 ViT plus an adapter/decoder segmentation head.

    ``forward`` takes ImageNet-normalized ``(B, 3, H, W)`` images and returns
    logits at the input resolution, ``(B, num_classes, H, W)``. ``H`` and ``W``
    must be multiples of 32 (the adapter's ``DWConv`` constraint).

    The ViT is frozen. For the adapter decoders (``unet``, ``unetpp``,
    ``segformer``, ``deeplabv3plus``, ``upernet``) the trainable parts are the
    adapter and the decoder; for ``dpt`` only the decoder is trainable and it
    is fed by four ``get_intermediate_layers`` maps.

    Requires CUDA for the forward pass: ``DINOv3_Adapter.forward`` hardcodes
    ``torch.autocast("cuda", ...)``.
    """

    def __init__(
        self,
        arch: str = "vitl16_sat",
        decoder: str = "unet",
        num_classes: int = 150,
        weights: Union[str, Path, None] = None,
        adapter_kwargs: Union[dict, None] = None,
        keep_sync_bn: bool = False,
        **decoder_kwargs,
    ):
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {arch!r}, expected one of {ARCHITECTURES}")
        if decoder not in DECODERS:
            raise ValueError(f"unknown decoder {decoder!r}, expected one of {tuple(DECODERS)}")
        if adapter_kwargs and decoder not in ADAPTER_DECODERS:
            raise ValueError(f"adapter_kwargs only apply to adapter decoders {ADAPTER_DECODERS}, not {decoder!r}")

        from dinov3.eval.segmentation.models import BackboneLayersSet, _get_backbone_out_indices
        from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter

        self.arch = arch
        self.decoder_name = decoder
        self.num_classes = num_classes

        backbone = _build_vit(arch, weights)
        self.embed_dim = backbone.embed_dim
        self.out_indices = _get_backbone_out_indices(backbone, BackboneLayersSet.FOUR_EVEN_INTERVALS)

        if decoder in ADAPTER_DECODERS:
            kwargs = dict(adapter_kwargs or {})
            kwargs.setdefault("interaction_indexes", self.out_indices)
            self.adapter = DINOv3_Adapter(backbone, **kwargs)  # freezes the ViT internally
            if not keep_sync_bn:
                _replace_sync_bn(self.adapter)
        else:
            backbone.requires_grad_(False)
            self.backbone = backbone

        self.decoder = DECODERS[decoder](self.embed_dim, num_classes, **decoder_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        if self.decoder_name in ADAPTER_DECODERS:
            feats = self.adapter(x)
        else:
            feats = self.backbone.get_intermediate_layers(
                x, n=self.out_indices, reshape=True, return_class_token=False, norm=True
            )
        return F.interpolate(self.decoder(feats), size=(h, w), mode="bilinear", align_corners=False)


def build_model(
    arch: str = "vitl16_sat",
    decoder: str = "unet",
    num_classes: int = 150,
    weights: Union[str, Path, None] = None,
    adapter_kwargs: Union[dict, None] = None,
    keep_sync_bn: bool = False,
    **decoder_kwargs,
) -> nn.Module:
    """Build a DINOv3 backbone + decoder segmentation network.

    Args:
        arch: Backbone name, one of :data:`ARCHITECTURES`.
        decoder: Decoder name, one of :data:`DECODERS`.
        num_classes: Number of output classes (1 for binary segmentation).
        weights: Optional local ViT checkpoint path; defaults to the pretrained
            weights for ``arch`` from the torch hub cache.
        adapter_kwargs: Extra keyword arguments for ``DINOv3_Adapter`` (not
            accepted by ``"dpt"``). ``interaction_indexes`` defaults to the
            four-even-intervals indices for the backbone depth.
        keep_sync_bn: Keep the adapter's ``nn.SyncBatchNorm`` layers instead of
            converting them to ``nn.BatchNorm2d`` (use under DDP).
        **decoder_kwargs: Forwarded to the decoder -- e.g. ``dims`` for UNet,
            ``decoder_channels`` for UNet++, ``hidden_dim``/``dropout`` for
            SegFormer, ``aspp_channels``/``atrous_rates`` for DeepLabV3+,
            ``channels``/``pool_bins`` for UPerNet, and
            ``channels``/``post_process_channels`` for DPT.

    Returns:
        The model, on CPU; move it with ``.to(device)`` (the forward pass
        requires CUDA).
    """
    return DINOv3SegNet(
        arch=arch,
        decoder=decoder,
        num_classes=num_classes,
        weights=weights,
        adapter_kwargs=adapter_kwargs,
        keep_sync_bn=keep_sync_bn,
        **decoder_kwargs,
    )