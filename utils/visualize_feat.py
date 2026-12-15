#!/usr/bin/env python3
"""Visualize DINOv3 patch features over large (remote-sensing) images.

A large image is split into a non-overlapping grid of tiles, each tile is pushed
through a raw DINOv3 ViT backbone, the per-tile patch feature maps are stitched
back into a single ``(C, H // 16, W // 16)`` map per requested layer, and each
map is turned into an RGB image with PCA. This is a library module: call
:func:`visualize_features` from your own code.

Usage
-----
>>> from visualize_feat import visualize_features
>>> results = visualize_features(
...     "/path/to/scene.tif",
...     "/path/to/out",
...     arch="vitl16_sat",
...     layers=[4, 11, 17, 23],
...     tile_size=512,
... )
>>> results[23]["rgb"].shape            # (H // 16, W // 16, 3)
>>> results[23]["png_path"]

Reusing one backbone across several images (avoids reloading the checkpoint):

>>> from visualize_feat import build_backbone
>>> model = build_backbone("vitl16_sat", device="cuda")
>>> for path in paths:
...     visualize_features(path, out_dir, layers=[23], model=model)

Passing an array in memory instead of a file:

>>> visualize_features(image=my_hwc_array, output_dir="out", layers=[11])

Notes
-----
* **Tile size changes the features.** :class:`RopePositionEmbedding` normalizes
  its coordinates by the *input* size (``coords = arange(0.5, H) / H``), so a
  tile sees different rotary frequencies than the whole image would. Tiled
  output is therefore *not* equal to a single full-image forward pass, and
  feature maps are only comparable across runs that use the same ``tile_size``.
* **Batch size causes a tiny numerical drift.** A run is bit-reproducible at a
  fixed ``batch_size``, but changing it reorders the CUDA kernel's reductions
  and shifts the output by ~6e-5 relative (measured: 4.8e-5 absolute against a
  feature std of 0.76, uniform across tiles). Keep ``batch_size`` fixed when
  comparing feature maps; the drift is invisible in a PCA image.
* Tiles are reflect-padded on the right/bottom to a multiple of ``tile_size``
  and the stitched map is cropped back to the original extent, so the whole
  image is covered.
* Feature maps (and therefore the PCA images) are inherently at 1/16 of the
  input resolution — one token per ViT patch. ``full_res=True`` writes the
  PNGs nearest-upsampled back to the original size, for display only.
* Extraction keeps one ``float32`` map per layer on the CPU. At 5000x5000 with
  ViT-L that is ~400 MB per layer; a pre-flight estimate is logged and a warning
  is emitted above 8 GiB. Whole-map processing is RAM-bound by design — imagery
  at the scale of 100k x 80k pixels would need windowed/disk-backed processing,
  which is out of scope here.
* This module uses the raw backbone only; ``DINOv3_Adapter`` multi-scale
  features are deliberately not used.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA

logger = logging.getLogger("dinov3")

try:  # tqdm is optional; progress degrades to a no-op
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None


# ImageNet statistics, matching dinov3/data/transforms.py.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHITECTURES = ("vitl16_sat", "vitb16_lvd")
ARCH_DEPTH = {"vitl16_sat": 24, "vitb16_lvd": 12}
PATCH_SIZE = 16

#: Log a warning when a single layer's feature map would exceed this many bytes.
MAX_MAP_BYTES_WARN = 8 * 2**30


# --------------------------------------------------------------------------- #
# Image loading
# --------------------------------------------------------------------------- #
def rescale_to_unit(arr: np.ndarray) -> np.ndarray:
    """Scale an image array to float32 in [0, 1] based on its dtype."""
    if arr.dtype == np.uint8:
        out = arr.astype(np.float32)
        out /= 255.0
        return out
    if arr.dtype == np.uint16:
        out = arr.astype(np.float32)
        out /= 65535.0
        return out
    if np.issubdtype(arr.dtype, np.floating):
        out = np.clip(arr, 0.0, 1.0)
        return out.astype(np.float32, copy=False)
    raise ValueError(f"unsupported image dtype {arr.dtype!r}; expected uint8, uint16 or a floating dtype")


def _select_channels(arr: np.ndarray) -> np.ndarray:
    """Make a (B, H, W) array 3-channel: replicate a single band, reject 2 bands."""
    if arr.shape[0] == 1:
        return np.repeat(arr, 3, axis=0)
    if arr.shape[0] != 3:
        raise ValueError(f"expected 1 or 3 bands, got {arr.shape[0]}")
    return arr


def _read_rasterio(path: Path, bands: Sequence[int]) -> np.ndarray:
    """Read 0-based ``bands`` from a GDAL-readable file as (len(bands), H, W)."""
    import rasterio

    with rasterio.open(path) as src:
        for band in bands:
            if not 0 <= band < src.count:
                raise ValueError(f"band {band} out of range for {path.name} (it has {src.count} bands)")
        return src.read([band + 1 for band in bands])  # rasterio band indexes are 1-based


def _read_pil(path: Path) -> np.ndarray:
    """Pillow fallback for PNG/JPEG; returns (3, H, W) uint8."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB")).transpose(2, 0, 1)


def load_image(path: str | Path, bands: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Load an image as a (3, H, W) float32 array in [0, 1].

    GDAL-readable files (GeoTIFF, ...) go through rasterio with band selection;
    anything Pillow can open is read as RGB. ``bands`` is ignored on the Pillow
    path, which always yields 3 channels.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"input image does not exist: {path}")

    try:
        import rasterio
    except ImportError:  # pragma: no cover - rasterio is expected to be present
        logger.warning("rasterio is not installed; falling back to Pillow for %s", path.name)
        arr = _read_pil(path)
    else:
        try:
            arr = _read_rasterio(path, bands)
        except rasterio.errors.RasterioIOError:
            logger.warning("rasterio could not open %s; falling back to Pillow", path.name)
            arr = _read_pil(path)

    return rescale_to_unit(_select_channels(arr))


def as_chw(image: np.ndarray) -> np.ndarray:
    """Normalize a caller-supplied array to (3, H, W) float32 in [0, 1].

    Accepts (H, W), (H, W, 1) or (H, W, 3) layouts in any dtype supported by
    :func:`rescale_to_unit`.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3 and arr.shape[0] in (1, 3):
        pass  # already channels-first
    elif arr.ndim == 3 and arr.shape[-1] in (1, 3):
        arr = arr.transpose(2, 0, 1)
    else:
        raise ValueError(f"expected an (H, W), (H, W, 1) or (H, W, 3) image, got shape {arr.shape}")
    return rescale_to_unit(_select_channels(arr))


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def compute_padded_dims(h: int, w: int, tile: int) -> tuple[int, int]:
    """Round h and w up to multiples of ``tile``."""
    return ((h + tile - 1) // tile) * tile, ((w + tile - 1) // tile) * tile


def pad_image_tensor(img: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    """Pad a (3, H, W) tensor on the right/bottom to (3, pad_h, pad_w).

    Uses reflect padding, falling back to replicate on an axis whose padding
    would meet or exceed its size (which ``F.pad(mode="reflect")`` rejects).
    """
    h, w = img.shape[-2], img.shape[-1]
    if pad_h < h or pad_w < w:
        raise ValueError(f"cannot pad image of shape {(h, w)} down to {(pad_h, pad_w)}")

    if pad_w > w:
        img = F.pad(img, (0, pad_w - w, 0, 0), mode="reflect" if pad_w - w < w else "replicate")
    if pad_h > h:
        img = F.pad(img, (0, 0, 0, pad_h - h), mode="reflect" if pad_h - h < h else "replicate")
    return img


def tile_origins(pad_h: int, pad_w: int, tile: int) -> list[tuple[int, int]]:
    """Row-major (y, x) pixel origins of every tile covering a padded image."""
    n_h, n_w = pad_h // tile, pad_w // tile
    return [(row * tile, col * tile) for row in range(n_h) for col in range(n_w)]


def crop_to_original(maps: list[torch.Tensor], h: int, w: int) -> Iterator[torch.Tensor]:
    """Lazily crop stitched maps back to the original image extent (in patch units).

    Uses ``ceil`` so that an image whose size is not a multiple of the patch
    size keeps all of its content; the overhang comes from reflected padding.

    This is a generator: each padded map is cropped on demand and its slot in
    ``maps`` is set to ``None``, so the padded copy is released before the next
    one is produced. These maps can be many GiB each, and eagerly cropping all
    of them would double the resident memory.
    """
    out_h = (h + PATCH_SIZE - 1) // PATCH_SIZE
    out_w = (w + PATCH_SIZE - 1) // PATCH_SIZE
    for i in range(len(maps)):
        cropped = maps[i][:, :out_h, :out_w].contiguous()
        maps[i] = None
        yield cropped


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def normalize_batch(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Apply ImageNet normalization to a (B, 3, H, W) batch in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (batch - mean) / std


def build_batch(img: torch.Tensor, origins: Sequence[tuple[int, int]], tile: int, device: torch.device) -> torch.Tensor:
    """Stack tiles at ``origins`` from a (3, H, W) image into a (B, 3, tile, tile) batch."""
    tiles = [img[:, y0 : y0 + tile, x0 : x0 + tile] for y0, x0 in origins]
    return torch.stack(tiles).to(device, non_blocking=True)


@torch.inference_mode()
def extract_batch(
    model: torch.nn.Module, batch: torch.Tensor, layers: Sequence[int], *, bf16: bool = False
) -> tuple[torch.Tensor, ...]:
    """Run one forward pass and return one (B, C, h, w) feature map per layer.

    Outputs are ordered by ascending block index, matching the sorted ``layers``.
    """
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        return model.get_intermediate_layers(batch, n=list(layers), reshape=True, return_class_token=False, norm=True)


def extract_and_stitch(
    model: torch.nn.Module,
    img: torch.Tensor,
    layers: Sequence[int],
    *,
    tile: int,
    batch_size: int,
    device: torch.device,
    embed_dim: int,
    bf16: bool = False,
    progress: bool = True,
) -> list[torch.Tensor]:
    """Extract patch features for every tile and stitch them into full-image maps.

    Returns one ``(embed_dim, pad_h // 16, pad_w // 16)`` float32 CPU tensor per
    layer, in the same order as ``layers`` (which must be sorted ascending).
    """
    pad_h, pad_w = img.shape[-2], img.shape[-1]
    patch = tile // PATCH_SIZE
    origins = tile_origins(pad_h, pad_w, tile)

    maps = [torch.empty((embed_dim, pad_h // PATCH_SIZE, pad_w // PATCH_SIZE), dtype=torch.float32) for _ in layers]

    batches = range(0, len(origins), batch_size)
    if progress and _tqdm is not None:
        batches = _tqdm(batches, desc=f"extract {len(origins)} tiles x {len(layers)} layers", unit="batch")

    for start in batches:
        chunk = origins[start : start + batch_size]
        batch = normalize_batch(build_batch(img, chunk, tile, device), device)
        outputs = extract_batch(model, batch, layers, bf16=bf16)

        for offset, (y0, x0) in enumerate(chunk):
            py, px = y0 // PATCH_SIZE, x0 // PATCH_SIZE
            for layer_idx, out in enumerate(outputs):
                maps[layer_idx][:, py : py + patch, px : px + patch].copy_(out[offset].float())

    logger.info("stitched %d tiles into %dx%d patch maps", len(origins), pad_h // PATCH_SIZE, pad_w // PATCH_SIZE)
    return maps


# --------------------------------------------------------------------------- #
# PCA visualization
# --------------------------------------------------------------------------- #
def sample_token_indices(n_tokens: int, max_samples: int, seed: int) -> np.ndarray:
    """Deterministic sorted subsample of token indices, used to fit the PCA."""
    rng = np.random.default_rng(seed)
    count = min(n_tokens, max_samples)
    return np.sort(rng.choice(n_tokens, size=count, replace=False))


def fit_pca(subsample: np.ndarray) -> PCA:
    """Fit the 3-component whitened PCA used for the RGB projection.

    ``whiten=True`` forces the deterministic full SVD solver, so reproducibility
    depends only on the token subsample.
    """
    return PCA(n_components=3, whiten=True).fit(subsample)


def map_row_chunks(map_tensor: torch.Tensor, chunk_rows: int = 128) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(row_offset, (rows * W, C) array)`` slabs of a (C, H, W) map."""
    channels, height, _ = map_tensor.shape
    for y0 in range(0, height, chunk_rows):
        slab = map_tensor[:, y0 : y0 + chunk_rows]
        yield y0, slab.permute(1, 2, 0).reshape(-1, channels).numpy()


def pca_to_rgb(pca: PCA, map_tensor: torch.Tensor, chunk_rows: int = 128) -> np.ndarray:
    """Project a (C, H, W) feature map to an (H, W, 3) RGB image in [0, 1].

    Follows the notebook recipe: PCA-project the tokens, then map each component
    through ``sigmoid(2 * x)``. Projection is done in row chunks so the full
    ``(H * W, C)`` matrix is never materialized.
    """
    _, height, width = map_tensor.shape
    rgb = np.empty((height, width, 3), dtype=np.float32)
    for y0, slab in map_row_chunks(map_tensor, chunk_rows):
        projected = pca.transform(slab)
        rows = projected.shape[0] // width
        rgb[y0 : y0 + rows] = (1.0 / (1.0 + np.exp(-2.0 * projected))).reshape(rows, width, 3)
    return rgb


def _to_uint8(rgb: np.ndarray) -> np.ndarray:
    """Quantize an (H, W, 3) float image in [0, 1] to uint8; uint8 passes through."""
    if np.issubdtype(rgb.dtype, np.integer):
        return rgb
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def upscale_nearest(rgb: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nearest-neighbour upsample a patch-grid (H, W, 3) image to (h, w, 3), uint8.

    Display-only: the underlying feature grid stays at 1/16 resolution. The
    patch map may include one overhang row/column from reflected padding
    (ceil grid), which nearest sampling blends into the image edge.
    """
    quantized = _to_uint8(rgb)
    if (w, h) == (quantized.shape[1], quantized.shape[0]):
        return quantized
    return np.asarray(Image.fromarray(quantized).resize((w, h), Image.NEAREST))


def save_rgb_png(rgb: np.ndarray, path: str | Path) -> Path:
    """Write an (H, W, 3) image (float in [0, 1] or uint8) to ``path`` as 8-bit PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8(rgb)).save(path)
    return path


def show_rgb(rgb: np.ndarray, title: str | None = None) -> None:
    """Display an RGB image with matplotlib (blocking)."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 8))
    plt.imshow(rgb)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def build_backbone(
    arch: str = "vitl16_sat", weights: str | Path | None = None, device: str | torch.device = "cuda"
) -> torch.nn.Module:
    """Build a raw DINOv3 ViT backbone in eval mode.

    ``weights`` may be a local checkpoint path; by default the pretrained weights
    for ``arch`` are used, which resolve to the torch hub cache and therefore
    work offline.
    """
    from dinov3.hub.backbones import Weights, dinov3_vitb16, dinov3_vitl16

    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}, expected one of {ARCHITECTURES}")

    # check_hash only applies to the built-in Weights enums; a caller-supplied
    # path carries no known hash for the factory to verify against.
    use_local = weights is not None
    spec = str(Path(weights).expanduser().resolve()) if use_local else None

    if arch == "vitl16_sat":
        model = dinov3_vitl16(weights=spec or Weights.SAT493M, check_hash=not use_local)
    else:
        model = dinov3_vitb16(weights=spec or Weights.LVD1689M, check_hash=not use_local)

    return model.to(device).eval()


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _validate(
    layers: Sequence[int], tile_size: int, batch_size: int, pca_samples: int, device: torch.device, bf16: bool
) -> list[int]:
    if tile_size % PATCH_SIZE != 0:
        raise ValueError(f"tile_size must be a multiple of {PATCH_SIZE}, got {tile_size}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if pca_samples < 1:
        raise ValueError(f"pca_samples must be >= 1, got {pca_samples}")
    if not layers:
        raise ValueError("at least one layer index is required")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device is cuda but CUDA is not available")
    if bf16 and device.type != "cuda":
        raise ValueError(f"bf16 requires a CUDA device, got {device}")

    ordered = sorted(set(layers))
    return ordered


def _prepare_output_dir(output_dir: str | Path | None) -> Path | None:
    if output_dir is None:
        return None
    path = Path(output_dir)
    if path.exists() and not path.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log_memory_estimate(patch_h: int, patch_w: int, embed_dim: int, n_layers: int) -> None:
    per_map = embed_dim * patch_h * patch_w * 4
    total = per_map * n_layers
    logger.info(
        "feature maps: %d layer(s) x %.1f MB = %.1f MB resident (float32, CPU)",
        n_layers,
        per_map / 1e6,
        total / 1e6,
    )
    if total > MAX_MAP_BYTES_WARN:
        logger.warning(
            "feature maps need %.1f GiB; consider fewer layers, a larger tile_size or windowed processing",
            total / 2**30,
        )


def visualize_features(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    arch: str = "vitl16_sat",
    weights: str | Path | None = None,
    layers: Sequence[int] | None = None,
    tile_size: int = 512,
    batch_size: int = 8,
    bands: Sequence[int] = (0, 1, 2),
    device: str | torch.device = "cuda",
    bf16: bool = False,
    seed: int = 0,
    pca_samples: int = 200_000,
    save_feats: bool = False,
    full_res: bool = False,
    show: bool = False,
    progress: bool = True,
    model: torch.nn.Module | None = None,
    image: np.ndarray | None = None,
) -> dict[int, dict]:
    """Extract and PCA-visualize DINOv3 patch features for one image.

    Args:
        input_path: Image to read (GeoTIFF via rasterio, else Pillow). Mutually
            exclusive with ``image``.
        output_dir: Directory for the ``.pca.png`` / ``.feats.pt`` outputs. When
            ``None`` nothing is written and only the returned arrays are produced.
        arch: One of :data:`ARCHITECTURES`.
        weights: Optional local checkpoint path; defaults to the pretrained
            weights for ``arch`` from the torch hub cache.
        layers: 0-based transformer block indices, e.g. ``[4, 11, 17, 23]``.
            Each layer gets its own PCA image. Defaults to the final block of
            ``arch``.
        tile_size: Square tile edge in pixels; a multiple of 16. Tiles are
            non-overlapping and the image is reflect-padded to fit.
        batch_size: Tiles per forward pass.
        bands: 0-based band indices, used only on the rasterio path. Give one
            band to have it replicated to RGB, or three for a true color image.
        device: Torch device string.
        bf16: Run the backbone under bf16 autocast (CUDA only). RoPE stays fp32,
            matching the model's training regime; expect ~1e-3 relative feature
            deltas.
        seed: Seed for the PCA token subsample.
        pca_samples: Cap on the number of tokens used to fit the PCA.
        save_feats: Also write each layer's feature map to ``.feats.pt``.
        full_res: Save the PNGs nearest-upsampled to the original image size
            (display only; the returned ``rgb``/``features`` and ``.feats.pt``
            stay at the 1/16 patch resolution).
        show: Call matplotlib ``show()`` per layer (blocking).
        progress: Show a tqdm progress bar.
        model: Pre-built backbone to reuse across calls.
        image: Image array (``(H, W)``, ``(H, W, 1)`` or ``(H, W, 3)``, any
            dtype) instead of reading ``input_path``.

    Returns:
        ``{layer_index: {"features": Tensor, "rgb": ndarray, "png_path": Path | None,
        "feats_path": Path | None}}`` with ``features`` on the CPU and ``rgb`` in
        [0, 1] of shape ``(H // 16, W // 16, 3)``.
    """
    if (input_path is None) == (image is None):
        raise ValueError("provide exactly one of input_path or image")
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}, expected one of {ARCHITECTURES}")

    if layers is None:  # default to the final block
        layers = (ARCH_DEPTH[arch] - 1,)

    torch_device = torch.device(device)
    ordered_layers = _validate(layers, tile_size, batch_size, pca_samples, torch_device, bf16)

    out_dir = _prepare_output_dir(output_dir)

    if image is not None:
        chw = as_chw(image)
        stem = "image"
    else:
        chw = load_image(input_path, bands)
        stem = Path(input_path).stem

    _, height, width = chw.shape
    logger.info("image %s: %dx%d, %s", stem, height, width, "3x float32 [0,1] after band selection")

    pad_h, pad_w = compute_padded_dims(height, width, tile_size)
    if pad_h != height or pad_w != width:
        logger.info("padded %dx%d to %dx%d for %dpx tiles", height, width, pad_h, pad_w, tile_size)

    backbone = model if model is not None else build_backbone(arch, weights, torch_device)
    depth = getattr(backbone, "n_blocks", ARCH_DEPTH.get(arch))
    for layer in ordered_layers:
        if layer >= depth:
            raise ValueError(f"layer {layer} is out of range for the backbone (depth {depth})")
    embed_dim = backbone.embed_dim

    patch_h, patch_w = pad_h // PATCH_SIZE, pad_w // PATCH_SIZE
    _log_memory_estimate(patch_h, patch_w, embed_dim, len(ordered_layers))
    logger.info("extracting layers %s with %s", ordered_layers, arch)

    padded = pad_image_tensor(torch.from_numpy(chw), pad_h, pad_w)
    del chw
    maps = extract_and_stitch(
        backbone,
        padded,
        ordered_layers,
        tile=tile_size,
        batch_size=batch_size,
        device=torch_device,
        embed_dim=embed_dim,
        bf16=bf16,
        progress=progress,
    )
    del padded

    results: dict[int, dict] = {}
    for layer, map_tensor in zip(ordered_layers, crop_to_original(maps, height, width)):
        channels, map_h, map_w = map_tensor.shape
        indices = sample_token_indices(map_h * map_w, pca_samples, seed)
        rows, cols = indices // map_w, indices % map_w
        subsample = map_tensor.permute(1, 2, 0)[rows, cols].numpy()
        logger.info("layer %d: fitting PCA on %d/%d tokens", layer, len(indices), map_h * map_w)

        rgb = pca_to_rgb(fit_pca(subsample), map_tensor)
        del subsample

        png_path = feats_path = None
        if out_dir is not None:
            png_rgb = upscale_nearest(rgb, height, width) if full_res else rgb
            png_path = save_rgb_png(png_rgb, out_dir / f"{stem}.layer{layer}.pca.png")
            if save_feats:
                feats_path = out_dir / f"{stem}.layer{layer}.feats.pt"
                torch.save(
                    {
                        "layer_index": layer,
                        "features": map_tensor,
                        "arch": arch,
                        "tile_size": tile_size,
                        "patch_grid": (map_h, map_w),
                        "seed": seed,
                        "input": str(input_path) if input_path is not None else "<array>",
                    },
                    feats_path,
                )
            logger.info("layer %d: wrote %s", layer, png_path.name)

        if show:
            show_rgb(rgb, title=f"{stem} layer {layer}")

        results[layer] = {
            "features": map_tensor,
            "rgb": rgb,
            "png_path": png_path,
            "feats_path": feats_path,
        }

    return results
