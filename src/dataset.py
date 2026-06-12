from torch.utils.data import ConcatDataset
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    CropForegroundd,
    Orientationd,
    Spacingd,
    DivisiblePadd,     
    RandAffined,          
    RandRotated,         
    RandGaussianNoised    
)

def get_transforms():
    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            CropForegroundd(keys=["image", "label"], source_key="image"),        
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
            DivisiblePadd(["image", "label"], 16)
        ]
    )

    val_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
            DivisiblePadd(["image", "label"], 16)
        ]
    )

    augm_transforms = Compose(
        [
            RandAffined(keys=['image', 'label'], prob=0.5, translate_range=10), 
            RandRotated(keys=['image', 'label'], prob=0.5, range_x=10.0),
            RandGaussianNoised(keys='image', prob=0.5),
        ]
    )
    return train_transforms, val_transforms, augm_transforms


def get_heart_datasets_and_dataloaders(train_files, val_files, train_transforms, val_transforms, augm_transforms):
    train_ds = CacheDataset(data=train_files, transform=train_transforms)

    augm_ds= CacheDataset(data=train_files, transform=[train_transforms, augm_transforms])


    train_ds = ConcatDataset([train_ds, augm_ds])

    train_loader = DataLoader(train_ds)

    val_ds = CacheDataset(data=val_files, transform=val_transforms)
    val_loader = DataLoader(val_ds)
    return train_ds, val_ds, train_loader, val_loader