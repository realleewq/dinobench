# dinobench

[English](README.en.md) | [中文](README.md)

基于 DINOv3 的语义分割项目：以冻结的 DINOv3为特征提取骨干网络， 接入6种常规解码器，输出全分辨率 logits，并附带 PyTorch Lightning 训练封装与数据工具。如项目名称dinobench（DINOv3 Benchmark）所示，此项目方便您快速验证各数据集在DINOV3骨干网络下的基本性能表现。

- **Backbone**：`vitb16_lvd`（ViT-B/16, LVD1689M）、`vitl16_sat`（ViT-L/16, SAT493M）
- **解码器**：`unet`、`unetpp`、`segformer`、`deeplabv3plus`、`upernet`，`DPT`
- **损失**：`DiceLoss`、`FocalLoss`、`CrossEntropyDiceLoss`（多分类/二分类，`utils/losses.py`；`CrossEntropyDiceLoss` = 0.5×CE + 0.5×Dice）



## 环境

```bash
conda env create -f environment.yml
conda activate dinobench
```

- DINOV3预训练权重需要您自行下载，并在训练时作为参数传入

## 快速开始


```

### 构建模型

```python
import torch
from utils.model import build_model

model = build_model(arch="vitl16_sat", decoder="unet", num_classes=150).cuda()

images = torch.randn(2, 3, 512, 512, device="cuda")  # H、W 必须是 32 的倍数
with torch.no_grad():
    logits = model(images)                            # (2, 150, 512, 512)
```

- ViT 默认冻结：adapter 解码器训练 adapter + decoder，`dpt` 只训练 decoder。

- 输入 H、W 必须为 32 的倍数（adapter 中 DWConv 的约束）。



### 训练

```bash
python train.py --data-root /path/to/dataset \
    --arch vitb16_lvd --decoder unet --num-classes 2
```

- 数据目录需满足`<root>/{train,valid}/{images,masks}`，影像/掩膜同名）。影像必须是 `.tif/.tiff/.jpeg/.jpg/.png/.jp2/.webp` 之一（valid 需使用相同后缀）。
- 日志用 CSV（无 tensorboard 依赖）；checkpoint 按验证 `mIOU` 保存 best 并保留 `last.ckpt`。
- 输出位于 `outputs/<run_name>/`：`checkpoints/*.ckpt` 与 `lightning_logs/version_0/metrics.csv`。`--resume <ckpt>` 继续训练。


### 评估

```bash
python eval.py --ckpt best.ckpt \
    --decoder unet --data-root /path/to/dataset/valid 
    --out-csv eval/unet_valid.csv --sample 10
```

- `--out-csv` 精度统计文件（pixel acc、macro P/R/F1/mIoU）。
- `--mean/--std` 建议传训练集统计值（`train.py` 日志会打印）；缺省时对评估集自行统计并提示。
- `--sample N` 随机抽取 N 张测试数据，输出可视化数据；`--sample 0`（默认）不导出。


### 大幅影像推理

```bash
python rs_infer.py --img /path/to/scene.tif --out /path/to/scene.pred.tif \
    --ckpt outputs/run/checkpoints/last.ckpt --decoder unet
```

- 滑窗分块推理（`--winsize`/`--overlap`），重叠区逐像素取最大概率融合，内存与切片数无关；输出单波段 uint8 类别索引栅格（nodata=0，继承输入影像的 CRS 与范围）。
- `--out` 以 `.geojson` 结尾时调用 `gdal_polygonize` 输出类别矢量。
- `--mean/--std` 建议传训练集统计值；缺省时对输入影像自行统计。


### 特征可视化

```bash
python rs_feat.py --input /path/to/scene.tif --layers 4 11 17 23
```

- 用冻结 ViT 提取各 transformer 层的 patch 特征，PCA 降为 3 主成分后按 `sigmoid(2x)` 映射为 RGB，每层一张 PNG，输出到 `<输入名>_feat_vis/`（分辨率 1/16）。
- `--save-feats` 同时保存 float32 特征图（`.feats.pt`）；`--bf16` 加速前向（仅 CUDA）。
- 结果与 `--tile-size`/`--batch-size` 有关（RoPE 按切片尺寸归一化），对比实验需保持一致。

示例：DeepGlobe LUCC 的 `10233_sat.jpg` 原始影像与 layer 4/11/17/23 的 PCA 可视化对比（`--layers 4 11 17 23 --full-res`，原始文件见 [assets/](assets/)）：

![原始影像与各层 PCA 对比](assets/10233_sat_pca_compare.png)


## 基准测试

冻结 DINOv3 `vitl16_sat`（SAT493M）骨干 + 各分割解码器，在以下遥感语义分割基准上的 mIoU：

| 数据集 | 评估口径 | unet | unetpp | segformer | deeplabv3plus | upernet | dpt |
|---|---|---|---|---|---|---|---|
| LoveDA | 官方 Val，7 类语义 mIoU（排除 NoData） | 0.5154 | 0.5209 | 0.5195 | 0.5031 | 0.5003 | 0.5138 |
| ISPRS Potsdam | 4 个 held-out tile，5 类 mIoU（不含 Clutter） | 0.8110 | 0.8094 | 0.8149 | 0.8162 | 0.8171 | 0.8096 |
| DeepGlobe LUCC | 161 张 held-out 影像，6 类 mIoU | 0.7443 | 0.7439 | 0.7394 | 0.7328 | 0.7368 | 0.7237 |




## 许可证

本项目代码为内部专有，见 [LICENSE](LICENSE)。`dinov3/` 为 Meta 的 vendored 代码，适用 DINOv3 License（[dinov3/LICENSE.md](dinov3/LICENSE.md)）；运行时下载的 DINOv3 预训练权重同样受该许可证约束。
