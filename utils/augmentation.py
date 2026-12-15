import albumentations as A
from albumentations.pytorch import ToTensorV2


class BaseAugmentaion:
    def __call__(self, mean,std,mode='train',max_pixel_value=255.0):
        # A.Normalize 的公式为 (img - mean * max_pixel_value) / (std * max_pixel_value)；
        # mean/std 需要与 max_pixel_value 同一尺度。原始像素统计值配合 max_pixel_value=1
        # 即按原始值标准化 (img - mean) / std，适配 8/16 位及任意实际取值范围。
        normalize = A.Normalize(mean=mean, std=std, max_pixel_value=max_pixel_value)
        if mode == 'train':
            return A.Compose([A.HorizontalFlip(),A.VerticalFlip(),A.RandomRotate90(),normalize,ToTensorV2()])
        elif mode == 'val':
            return A.Compose([normalize,ToTensorV2()])
        else:
            raise ValueError(f"Invalid mode, expected 'train' and 'val',got {mode}.")


