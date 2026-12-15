
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import sys
import threading

import numpy as np
import rasterio as rio
import rasterio.windows as windows

def _prefetch_windows(img, driver, coors, maxsize):
    """Yield (window, array) pairs in order, reading ahead in a background thread.

    Reads and writes are I/O bound and independent, so overlapping them keeps
    the input stream sequential while tiles are being written. Each thread
    opens its own rasterio dataset handle (handles are not thread-safe).

    Args:
        img (str): Input raster path.
        driver (str): Rasterio driver name for the input.
        coors (iterable): (x, y, width, height) windows, in read order.
        maxsize (int): Prefetch queue depth; <= 0 disables prefetching. Memory
            held is roughly ``maxsize`` tile arrays plus one in flight, each
            ``bands * height * width * dtype.itemsize`` bytes.

    Yields:
        (coors item, numpy array) in the same order as ``coors``.

    Notes:
        A reader blocked inside a single ``read()`` (e.g. a stalled network
        mount) cannot be interrupted; the consumer waits until that read
        returns or fails.
    """
    if maxsize <= 0:
        with rio.open(img, driver=driver) as ds:
            for c in coors:
                yield c, ds.read(window=windows.Window(*c))
        return

    q = queue.Queue(maxsize=maxsize)
    stop = threading.Event()
    sentinel = object()
    error_tag = object()

    def put(item):
        """Enqueue ``item`` unless the consumer has already gone away."""
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def reader():
        # BaseException so the reader can never die without telling the
        # consumer; otherwise the consumer would wait on the queue forever.
        try:
            with rio.open(img, driver=driver) as ds:
                for c in coors:
                    if stop.is_set():
                        return
                    ary = ds.read(window=windows.Window(*c))
                    if not put((c, ary)):
                        return
            put(sentinel)
        except BaseException as exc:
            put((error_tag, exc))

    thread = threading.Thread(target=reader, name="raster-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                if thread.is_alive():
                    continue
                # The reader cannot enqueue anything else, so drain the
                # item it may have queued right as the timeout expired.
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    raise RuntimeError(
                        "raster prefetch reader terminated unexpectedly"
                    ) from None
            if item is sentinel:
                return
            if isinstance(item, tuple) and item[0] is error_tag:
                raise item[1]
            yield item
    finally:
        stop.set()
        thread.join(timeout=1)
        if thread.is_alive():
            print(
                "warning: raster prefetch reader still running after abort",
                file=sys.stderr,
            )


def raster_slice(outdir:str,img:str,winsize:int,overlap:int=0,prefix:str=None,ignore_value=None,to_npy=False,prefetch:int=8):
    """栅格影像切片工具

    Args:
        outdir (str): 输出结果文件夹。
        img (str): 输入影像。
        winsize (int):影像切片尺寸。
        overlap (int, optional): 相邻切片重叠像素数. Defaults to 0.
        prefix (str, optional): 影像切片名称前缀。最终结果将以'prefix_{x}_{y}_{xoff}_{yoff}.{tif|jpg|png,...}'名称存储。 Defaults to None.
        ignore_value (int,float, optional): Defaults to None.
        prefetch (int, optional): 后台预读的切片数，用于重叠读写 I/O；0 表示关闭预读。
            每个预读切片约占 winsize*winsize*波段数*数据类型字节数 内存。Defaults to 8.

    Returns:
        list[Path]: 输出切片路径，按行优先（上到下、左到右）顺序排列。
    """
    drivers = {'.tif':'GTiff','.tiff':'GTiff','.jpg':'JPEG','.jpeg':'JPEG','.png':'PNG'}
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True,parents=True)
    prefix= f"patch_{Path(img).stem}" if prefix is None else prefix
    suffix = Path(img).suffix
    imgds = rio.open(img,driver=drivers.get(suffix))
    assert winsize <= imgds.width and winsize <= imgds.height,f"Image size is too small to create image patch with size of {winsize}."
    meshcoor = lambda leng,step,ovlp: [i if i+step<=leng else leng-step for i in range(0,leng,step-ovlp)]
    xcoor = sorted(list(set(meshcoor(imgds.width,winsize,overlap))))
    ycoor = sorted(list(set(meshcoor(imgds.height,winsize,overlap))))
    # Row-major order keeps input reads sequential on cold caches.
    coors = [(x,y,winsize,winsize) for y in ycoor for x in xcoor]
    prof = imgds.profile
    rets = []
    if not to_npy:
        windows_iter = _prefetch_windows(img, drivers.get(suffix), coors, prefetch)
        try:
            for c, ary in windows_iter:
                name = outdir / f"{prefix}_{c[0]}_{c[1]}_{c[2]}_{c[3]}{suffix}"
                if ignore_value is not None and np.all(ary==ignore_value):
                    continue
                prof.update(transform=imgds.window_transform(windows.Window(*c)),width=winsize,height=winsize)
                with rio.open(name,'w',**prof) as f:
                    f.write(ary)
                rets.append(name)
        finally:
            try:
                windows_iter.close()
            finally:
                imgds.close()
        return rets
    else:
        dsary = imgds.read()
        xcoor = xcoor[1:]
        ycoor = ycoor[1:]
        arys = []
        for x in xcoor:
            for y in ycoor:
                if dsary.ndim == 2:
                    ary = dsary[x:x+winsize,y:y+winsize]
                elif dsary.ndim == 3:
                    ary = dsary[:,x:x+winsize,y:y+winsize]
                else:
                    raise ValueError(f"Unsupport ndim {dsary.ndim}.")
                arys.append((outdir/f"{x}_{y}.npy",ary))
        def save_array(args):
            path,ary = args
            np.save(path, ary)
        with ThreadPoolExecutor(max_workers=4) as executor:
            executor.map(save_array, arys)