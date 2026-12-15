"""Semantic segmentation decoders on top of DINOv3 features.

``UNetDecoder``, ``UNetPPDecoder``, ``SegFormerDecoder``, ``DeepLabV3PlusDecoder``
and ``UPerNetDecoder`` consume the ``{"1": ..., "4": ...}`` dict returned by
``DINOv3_Adapter.forward``; ``DPTDecoder`` consumes four same-resolution maps
from ``backbone.get_intermediate_layers``. All decoders return stride-4 logits
``(B, num_classes, H/4, W/4)``.
"""

from .common import ConvBNAct, DoubleConv
from .deeplabv3plus import DeepLabV3PlusDecoder
from .dpt import DPTDecoder
from .segformer import SegFormerDecoder
from .unet import UNetDecoder
from .unetpp import UNetPPDecoder
from .upernet import UPerNetDecoder

__all__ = [
    "ConvBNAct",
    "DPTDecoder",
    "DeepLabV3PlusDecoder",
    "DoubleConv",
    "SegFormerDecoder",
    "UNetDecoder",
    "UNetPPDecoder",
    "UPerNetDecoder",
]
