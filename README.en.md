# dinobench

[English](README.en.md) | [中文](README.md)

DINOv3-based semantic segmentation: a frozen DINOv3 backbone extracts features, six conventional decoders produce full-resolution logits, plus PyTorch Lightning training wrappers and data utilities. As the name dinobench (DINOv3 Benchmark) suggests, this project lets you quickly gauge the baseline performance of each dataset under a DINOv3 backbone.

- **Backbone**: `vitb16_lvd` (ViT-B/16, LVD1689M), `vitl16_sat` (ViT-L/16, SAT493M)
- **Decoders**: `unet`, `unetpp`, `segformer`, `deeplabv3plus`, `upernet`, `dpt`
- **Losses**: `DiceLoss`, `FocalLoss`, `CrossEntropyDiceLoss` (multiclass/binary, `utils/losses.py`; `CrossEntropyDiceLoss` = 0.5×CE + 0.5×Dice)

## Environment

```bash
conda env create -f environment.yml
conda activate dinobench
```

- DINOv3 pretrained weights must be downloaded by yourself and passed as an argument when training.

## Quick Start

### Build a Model

```python
import torch
from utils.model import build_model

model = build_model(arch="vitl16_sat", decoder="unet", num_classes=150).cuda()

images = torch.randn(2, 3, 512, 512, device="cuda")  # H, W must be multiples of 32
with torch.no_grad():
    logits = model(images)                            # (2, 150, 512, 512)
```

- The ViT is frozen by default: adapter decoders train the adapter + decoder; `dpt` trains only the decoder.
- Input H, W must be multiples of 32 (the DWConv constraint in the adapter).

### Training

```bash
python train.py --data-root /path/to/dataset \
    --arch vitb16_lvd --decoder unet --num-classes 2
```

- The data directory must follow `<root>/{train,valid}/{images,masks}` with matching image/mask names. Images must be one of `.tif/.tiff/.jpeg/.jpg/.png/.jp2/.webp` (the valid split must use the same suffix).
- Logging uses CSV (no tensorboard dependency); checkpoints save the best validation `mIOU` plus `last.ckpt`.
- Outputs go to `outputs/<run_name>/`: `checkpoints/*.ckpt` and `lightning_logs/version_0/metrics.csv`. `--resume <ckpt>` continues training.

### Evaluation

```bash
python eval.py --ckpt best.ckpt \
    --decoder unet --data-root /path/to/dataset/valid \
    --out-csv eval/unet_valid.csv --sample 10
```

- `--out-csv` writes the accuracy report (pixel acc, macro P/R/F1/mIoU).
- `--mean/--std` should be the training-set statistics (printed in the `train.py` log); when omitted they are computed from the eval set with a hint.
- `--sample N` randomly picks N test images and exports visualizations; `--sample 0` (default) exports nothing.

### Large-Scene Inference

```bash
python rs_infer.py --img /path/to/scene.tif --out /path/to/scene.pred.tif \
    --ckpt outputs/run/checkpoints/last.ckpt --decoder unet
```

- Sliding-window inference (`--winsize`/`--overlap`); overlapping pixels are merged by per-pixel maximum class probability, with memory independent of the number of tiles. Output is a single-band uint8 class-index raster (nodata=0, inheriting the input's CRS and extent).
- When `--out` ends with `.geojson`, `gdal_polygonize` is used to produce class polygons.
- `--mean/--std` should be the training-set statistics; when omitted they are computed from the input image itself.

### Feature Visualization

```bash
python rs_feat.py --input /path/to/scene.tif --layers 4 11 17 23
```

- Patch features of each transformer layer are extracted with the frozen ViT, reduced to 3 principal components via PCA, and mapped to RGB with `sigmoid(2x)` — one PNG per layer, written to `<input-name>_feat_vis/` (1/16 resolution).
- `--save-feats` also saves the float32 feature maps (`.feats.pt`); `--bf16` speeds up the forward pass (CUDA only); `--full-res` nearest-upscales the PNGs back to the original image size (display only, the feature grid stays at 1/16).
- Results depend on `--tile-size`/`--batch-size` (RoPE is normalized per tile size); keep them fixed when comparing runs.

Example: the DeepGlobe LUCC `10233_sat.jpg` image versus its layer 4/11/17/23 PCA visualizations (`--layers 4 11 17 23 --full-res`; source files in [assets/](assets/)):

![Original image vs. per-layer PCA](assets/10233_sat_pca_compare.png)

## Benchmarks

Frozen DINOv3 `vitl16_sat` (SAT493M) backbone + each segmentation decoder, mIoU on the following remote-sensing semantic segmentation benchmarks:

| Dataset | Evaluation protocol | unet | unetpp | segformer | deeplabv3plus | upernet | dpt |
|---|---|---|---|---|---|---|---|
| LoveDA | official Val, 7-class semantic mIoU (NoData excluded) | 0.5154 | 0.5209 | 0.5195 | 0.5031 | 0.5003 | 0.5138 |
| ISPRS Potsdam | 4 held-out tiles, 5-class mIoU (Clutter excluded) | 0.8110 | 0.8094 | 0.8149 | 0.8162 | 0.8171 | 0.8096 |
| DeepGlobe LUCC | 161 held-out images, 6-class mIoU | 0.7443 | 0.7439 | 0.7394 | 0.7328 | 0.7368 | 0.7237 |

## License

The project code is proprietary/internal, see [LICENSE](LICENSE). The `dinov3/` directory is Meta's vendored code under the DINOv3 License ([dinov3/LICENSE.md](dinov3/LICENSE.md)); DINOv3 pretrained weights downloaded at runtime are also subject to that license.
