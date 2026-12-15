"""Per-band mean/std statistics for raster image datasets.

Tiles (e.g. ``raster_slice`` output) and full-size rasters follow the same
path: images are read in windows, so memory stays bounded. Large datasets can
be summarised approximately via file sampling (``max_images``) and pixel
budgeting (``max_pixels``). Outliers can be excluded with per-band percentile
trimming (``trim_percentiles``), whose thresholds are estimated from a pixel
sample.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.windows import Window

# 复用 raster_slice 的后台预读（独立句柄 + 线程重叠 I/O）。
from utils.raster_slice import _prefetch_windows

__all__ = ["compute_mean_std"]

_DEFAULT_SUFFIXES = (".tif", ".tiff")

PathLike = Union[str, Path]
Source = Union[PathLike, Iterable[PathLike]]


def _resolve_paths(source: Source, suffixes: Sequence[str], recursive: bool) -> list[Path]:
    """Expand a file, a directory (optionally recursive), or an iterable into paths."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            candidates = path.rglob("*") if recursive else path.iterdir()
            paths = sorted(
                p for p in candidates if p.is_file() and p.suffix.lower() in suffixes
            )
        elif path.is_file():
            paths = [path]
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    else:
        paths = [Path(p) for p in source]
    if not paths:
        raise ValueError(f"No images found in {source!r} (suffixes: {tuple(suffixes)}).")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image file(s): {missing[:5]}")
    return paths


def _windows(width: int, height: int, size: int):
    """Yield non-overlapping ``size`` x ``size`` windows covering the image."""
    for y in range(0, height, size):
        h = min(size, height - y)
        for x in range(0, width, size):
            yield Window(x, y, min(size, width - x), h)


def _combine(n1: float, mean1: float, m2_1: float,
             n2: float, mean2: float, m2_2: float) -> tuple[float, float, float]:
    """Merge two (count, mean, M2) states (Chan et al. parallel algorithm)."""
    if n2 == 0:
        return n1, mean1, m2_1
    if n1 == 0:
        return n2, mean2, m2_2
    n = n1 + n2
    delta = mean2 - mean1
    mean = mean1 + delta * n2 / n
    m2 = m2_1 + m2_2 + delta * delta * n1 * n2 / n
    return n, mean, m2


def _iter_windows(
    path: Path,
    ds,
    window_size: int,
    pixel_budget: Union[int, None],
    prefetch: int,
):
    """Yield window arrays of one image, honouring the pixel budget and prefetch policy."""
    bands = ds.count
    height, width = ds.height, ds.width
    # Nearest-neighbour decimation when the image exceeds its pixel budget.
    step = 1
    if pixel_budget is not None and height * width > pixel_budget:
        step = max(1, math.ceil(math.sqrt(height * width / pixel_budget)))

    windows = [
        (int(w.col_off), int(w.row_off), int(w.width), int(w.height))
        for w in _windows(width, height, window_size)
    ]
    if step > 1:
        for window in windows:
            yield ds.read(
                window=Window(*window),
                out_shape=(bands, max(1, window[3] // step), max(1, window[2] // step)),
                resampling=Resampling.nearest,
            )
    elif prefetch > 0 and len(windows) > 1:
        # 多窗口影像：后台线程预读，I/O 与统计计算重叠。
        for _, array in _prefetch_windows(path, None, windows, prefetch):
            yield array
    else:
        for window in windows:
            yield ds.read(window=Window(*window))


def _masked_values(array: np.ndarray, ignore_value: Union[float, None]) -> np.ndarray:
    """Cast to float64 and flatten to ``(bands, pixels)``, dropping all-band ignore pixels."""
    values = array.astype(np.float64)
    if ignore_value is not None:
        return values[:, ~np.all(values == ignore_value, axis=0)]
    return values.reshape(values.shape[0], -1)


def _band_values(
    values: np.ndarray,
    band: int,
    needs_finite: bool,
    lower: Union[np.ndarray, None],
    upper: Union[np.ndarray, None],
) -> np.ndarray:
    """Valid values of one band: finite, and inside the optional trim range."""
    band_values = values[band]
    if needs_finite:
        band_values = band_values[np.isfinite(band_values)]
    if lower is not None:
        mask = band_values >= lower[band]
        mask &= band_values <= upper[band]
        band_values = band_values[mask]
    return band_values


def _image_stats(
    path: Path,
    window_size: int,
    pixel_budget: Union[int, None],
    ignore_value: Union[float, None],
    prefetch: int,
    lower: Union[np.ndarray, None] = None,
    upper: Union[np.ndarray, None] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream one image; return per-band (count, mean, M2) as float64 arrays."""
    with rio.open(path) as ds:
        bands = ds.count
        needs_finite = any(np.issubdtype(dtype, np.floating) for dtype in ds.dtypes)
        counts = np.zeros(bands, dtype=np.float64)
        means = np.zeros(bands, dtype=np.float64)
        m2s = np.zeros(bands, dtype=np.float64)
        for array in _iter_windows(path, ds, window_size, pixel_budget, prefetch):
            values = _masked_values(array, ignore_value)
            for band in range(bands):
                band_values = _band_values(values, band, needs_finite, lower, upper)
                if band_values.size == 0:
                    continue
                band_mean = float(band_values.mean())
                band_m2 = float(((band_values - band_mean) ** 2).sum())
                counts[band], means[band], m2s[band] = _combine(
                    counts[band], means[band], m2s[band],
                    band_values.size, band_mean, band_m2,
                )
    return counts, means, m2s


def _image_sample(
    path: Path,
    window_size: int,
    pixel_budget: Union[int, None],
    ignore_value: Union[float, None],
    prefetch: int,
) -> list[np.ndarray]:
    """Collect per-band finite pixel samples for percentile estimation."""
    with rio.open(path) as ds:
        bands = ds.count
        needs_finite = any(np.issubdtype(dtype, np.floating) for dtype in ds.dtypes)
        parts: list[list[np.ndarray]] = [[] for _ in range(bands)]
        for array in _iter_windows(path, ds, window_size, pixel_budget, prefetch):
            values = _masked_values(array, ignore_value)
            for band in range(bands):
                band_values = _band_values(values, band, needs_finite, None, None)
                if band_values.size:
                    parts[band].append(band_values)
    return [
        np.concatenate(band_parts) if band_parts else np.empty(0, dtype=np.float64)
        for band_parts in parts
    ]


def _percentile_thresholds(
    samples: Sequence[np.ndarray], lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band ``(lower, upper)`` percentile thresholds over sampled values."""
    lower = np.empty(len(samples), dtype=np.float64)
    upper = np.empty(len(samples), dtype=np.float64)
    for band, values in enumerate(samples):
        if values.size == 0:
            raise ValueError(
                f"No valid pixels sampled for band {band}; cannot trim by percentile."
            )
        lower[band], upper[band] = np.percentile(values, [lo, hi])
    return lower, upper


def _run_parallel(func, items: Sequence, workers: int) -> list:
    """Map ``func`` over ``items``, using a thread pool when ``workers > 1``."""
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(func, items))
    return [func(item) for item in items]


def compute_mean_std(
    source: Source,
    *,
    suffixes: Sequence[str] = _DEFAULT_SUFFIXES,
    recursive: bool = False,
    max_images: Union[int, None] = None,
    max_pixels: Union[int, None] = None,
    window_size: int = 1024,
    prefetch: int = 4,
    workers: int = 1,
    ignore_value: Union[float, None] = None,
    trim_percentiles: Union[Sequence[float], None] = None,
    trim_sample_pixels: int = 250_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """统计影像数据集的逐波段均值与标准差（总体标准差，分母为像素数）。

    输入可以是单个影像、影像目录（默认仅扫描第一层）或路径列表。每幅影像
    按 ``window_size`` 分块流式读取，内存与影像大小无关，切片和整幅大图走
    同一路径；多窗口影像可后台预读（复用 ``raster_slice`` 机制）重叠 I/O
    与计算。统计量按 Chan 并行合并，避免大像素量下的精度损失。

    近似估计（可选，可叠加）：
    - ``max_images``：随机抽取指定数量的影像，固定 ``seed`` 可复现。
    - ``max_pixels``：总像素预算，均分到每幅影像；超出预算的影像按最近邻
      降采样读取，减少 I/O 和计算量，均值/标准差为近似值。
    - ``trim_percentiles``：逐波段剔除百分位之外的异常值（剔除而非截断），
      阈值由 ``trim_sample_pixels`` 预算的采样估算。

    Args:
        source: 影像路径、影像目录，或路径可迭代对象。数据集根目录请传
            ``<root>/train/images`` 这类影像目录，不要传含 train/valid 的根目录。
        suffixes: 目录扫描时使用的后缀（不区分大小写）。
        recursive: 是否递归扫描子目录。注意：若指向数据集根目录，``masks/``
            掩膜也会被统计；应传 ``images`` 目录。
        max_images: 最多使用的影像数；``None`` 表示全部。
        max_pixels: 近似估计的总像素预算；``None`` 表示精确统计。
        window_size: 流式读取窗口边长（像素）。
        prefetch: 每幅影像的后台预读窗口数（仅精确路径、多窗口时生效；
            ``0`` 关闭）。每个预读窗口约占
            ``window_size**2 * bands * dtype.itemsize`` 字节。
        workers: 并行读取线程数；每幅影像独立打开 rasterio 句柄。
        ignore_value: 若设置，所有波段都等于该值的像素会被排除（如 0 填充）。
        trim_percentiles: 逐波段百分位裁剪 ``(lo, hi)``；统计时排除落在
            ``[lo, hi]`` 之外的像素。``None``（默认）关闭，``(0, 100)``
            等价于关闭。阈值先采样估算，再用于完整统计。
        trim_sample_pixels: 估算百分位阈值的采样总像素预算，均分到每幅
            影像；超出预算的影像按最近邻降采样读取。采样内存约
            ``trim_sample_pixels * bands * 8`` 字节。
        seed: ``max_images`` 随机采样的随机种子。

    Returns:
        ``(mean, std)``：逐波段 float64 数组，形状 ``(bands,)``，波段顺序与
        rasterio 读取顺序一致。
    """
    if window_size < 1:
        raise ValueError(f"window_size must be positive, got {window_size}.")
    if prefetch < 0:
        raise ValueError(f"prefetch must be non-negative, got {prefetch}.")
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}.")
    if max_images is not None and max_images < 1:
        raise ValueError(f"max_images must be positive, got {max_images}.")
    if max_pixels is not None and max_pixels < 1:
        raise ValueError(f"max_pixels must be positive, got {max_pixels}.")
    if trim_percentiles is not None:
        try:
            bounds = tuple(trim_percentiles)
        except TypeError as exc:
            raise ValueError(
                f"trim_percentiles must be two numbers, got {trim_percentiles!r}."
            ) from exc
        if len(bounds) != 2:
            raise ValueError(
                f"trim_percentiles must have exactly 2 values, got {trim_percentiles!r}."
            )
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"trim_percentiles must be two numbers, got {trim_percentiles!r}."
            ) from exc
        if not 0.0 <= lo < hi <= 100.0:
            raise ValueError(
                f"trim_percentiles must satisfy 0 <= lo < hi <= 100, got {(lo, hi)}."
            )
        trim_percentiles = (lo, hi)
        if lo == 0.0 and hi == 100.0:
            trim_percentiles = None  # 全范围保留，等价于不裁剪。
        elif trim_sample_pixels < 1:
            raise ValueError(
                f"trim_sample_pixels must be positive, got {trim_sample_pixels}."
            )

    suffixes = tuple(s.lower() for s in suffixes)
    paths = _resolve_paths(source, suffixes, recursive)
    if max_images is not None and max_images < len(paths):
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(paths), size=max_images, replace=False))
        paths = [paths[int(i)] for i in indices]
    pixel_budget = None if max_pixels is None else max(1, max_pixels // len(paths))

    lower = upper = None
    if trim_percentiles is not None:
        # 第一遍：按采样预算估算逐波段百分位阈值。
        sample_budget = max(1, trim_sample_pixels // len(paths))

        def sample(path: Path):
            return _image_sample(path, window_size, sample_budget, ignore_value, prefetch)

        sample_states = _run_parallel(sample, paths, workers)
        bands = len(sample_states[0])
        for path, state in zip(paths, sample_states):
            if len(state) != bands:
                raise ValueError(
                    f"{path} has {len(state)} band(s), but {bands} were seen before."
                )
        band_samples = [
            np.concatenate([state[band] for state in sample_states])
            for band in range(bands)
        ]
        lower, upper = _percentile_thresholds(band_samples, *trim_percentiles)
        del sample_states, band_samples

    def process(path: Path):
        return _image_stats(
            path, window_size, pixel_budget, ignore_value, prefetch, lower, upper
        )

    states = _run_parallel(process, paths, workers)

    counts: Union[np.ndarray, None] = None
    means: Union[np.ndarray, None] = None
    m2s: Union[np.ndarray, None] = None
    for path, (count, mean, m2) in zip(paths, states):
        if counts is None:
            counts, means, m2s = count, mean, m2
            continue
        if count.size != counts.size:
            raise ValueError(
                f"{path} has {count.size} band(s), but {counts.size} were seen before."
            )
        for band in range(count.size):
            counts[band], means[band], m2s[band] = _combine(
                counts[band], means[band], m2s[band],
                count[band], mean[band], m2[band],
            )

    empty_bands = np.flatnonzero(counts == 0)
    if empty_bands.size:
        raise ValueError(
            f"No valid pixels collected for band(s) {empty_bands.tolist()}; "
            "check ignore_value, trim_percentiles, or the input images."
        )
    std = np.sqrt(np.maximum(m2s / counts, 0.0))
    return means, std
