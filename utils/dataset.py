import os
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio as rio
import torch

class SegDataset(torch.utils.data.Dataset):
    def __init__(self,datasetobj:str,transform:Optional[dict],mode='train',sample_suffix=('.tif','.tif'),ignore_size_check=False,task='binary'):
        super().__init__()
        self.trans = transform
        self.mode = mode
        self.ignore_size_check = ignore_size_check
        self.datasetobj = datasetobj
        self.task = task
        if isinstance(datasetobj,(str,Path,os.PathLike)):
            self._get_dir_samples(sample_suffix)
        elif isinstance(datasetobj,dict):
            self._get_dict_samples(sample_suffix)

        self.shuffle= False

    def _get_dir_samples(self,sample_suffix):
        d = Path(self.datasetobj) / self.mode / 'images'
        if self.mode == "valid" and not d.exists():
            d = self.root / 'train' / 'images'

        self.imgs = [i for i in d.glob("*") if str(i).endswith(sample_suffix[0])]
        self.msks = []
        for i in self.imgs:
            msk = i.parent.parent / 'masks' / i.with_suffix(sample_suffix[1]).name
            self.msks.append(msk)
        if not self.ignore_size_check:  # noqa: SIM102
            if self.mode == 'train' or self.mode.lower().startswith('val'):
                inva = []
                for i,m in zip(self.imgs,self.msks):
                    ids = rio.open(i)
                    mds = rio.open(m)
                    inva.append((ids.height,ids.width))
                    inva.append((mds.height,mds.width))
                    ids.close()
                    mds.close()
                inva = set(inva)
                if len(inva) > 1:
                    print(inva)
                    raise ValueError(f"Samples's size not equal.Expected size is {inva}.")
                
    def _get_dict_samples(self,sample_suffix=None):
        self.imgs = self.datasetobj.get(self.mode).get("images")
        self.msks = self.datasetobj.get(self.mode).get("masks")
        if not self.ignore_size_check:  # noqa: SIM102
            if self.mode == 'train' or  self.mode.lower().startswith('val'):
                inva = []
                for i,m in zip(self.imgs,self.msks):
                    ids = rio.open(i)
                    mds = rio.open(m)
                    inva.append((ids.height,ids.width))
                    inva.append((mds.height,mds.width))
                    ids.close()
                    mds.close()
                inva = set(inva)
                if len(inva) > 1:
                    print(inva)
                    raise ValueError(f"Samples's size not equal.Expected size is {inva}.")
    
    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        ds = rio.open(self.imgs[index])
        imary = ds.read()
        imary = np.transpose(imary,(1,2,0)).astype(np.float32)
        if self.mode == 'train' or self.mode == 'valid':
            ds = rio.open(self.msks[index])
            # When mask file is a single band image, MUST make sure the shape of `msary` is (height,width) rather than (1,height,width),
            # which will cause an Error in training process. Therefore the `squeeze` function was called here.
            # msary = ds.read().squeeze().astype(np.int64)
            msary = ds.read().squeeze().astype(np.float32 if self.task=='binary' else np.int64)
            ds.close()
            if self.trans is not None:
                data = self.trans(image=imary,mask=msary)
                if data['mask'].dtype == torch.int32 and self.task!='binary':
                    data['mask'] = data['mask'].to(torch.int64)
                return {'image':data['image'],'mask':data['mask'],'path':[str(self.imgs[index]),str(self.msks[index])]}
            else:
                return {'image':imary,'mask':msary,'path':[str(self.imgs[index]),str(self.msks[index])]}
        else:
            if self.trans is not None:
                data = self.trans(image=imary)
                return {'image':data['image'],'path':[str(self.imgs[index])]}
            else:
                return {'image':imary,'path':[str(self.imgs[index])]}