import matplotlib
matplotlib.use('TkAgg')
import torch
import matplotlib.pyplot as plt
from monai.networks.nets import UNet
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    CropForegroundd,
    Orientationd,
    Spacingd,
    DivisiblePadd,     
)
from monai.data import Dataset, DataLoader
from monai.networks.layers import Norm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet(
    spatial_dims=3,
    in_channels=1, 
    out_channels=2, 
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    dropout=0.2,
    norm=Norm.BATCH,
).to(device)

model_path = "./models/model1.pth"
model = torch.load(model_path, map_location=device, weights_only=False)
model.eval()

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

input_image = input('please enter your data pass: ')
label_image = input('please enter your data label pass: ')
data_dict = {
    "image": input_image,
    "label": label_image
}

val_ds = Dataset(data=[data_dict], transform=val_transforms)
val_loader = DataLoader(val_ds, batch_size=1)

images = []
outputs = []
labels = []

with torch.no_grad():
    for val_data in val_loader: 
        val_inputs, val_labels = (
            val_data["image"].to(device),
            val_data["label"].to(device),
        )
        images.append(val_inputs)
        outputs.append(model(val_inputs))
        labels.append(val_labels)

output = outputs[0]
label = labels[0][0][0]
image = images[0][0][0]

with torch.no_grad():
    pred_mask = torch.argmax(output.cpu(), dim=1)[0]

shape = image.shape
mid_h, mid_w, mid_d = shape[0] // 2, shape[1] // 2, shape[2] // 2

configs = [
    {"title": "Axial (Center)", "slice": mid_d, "axis": 2},
    {"title": "Coronal (Center)", "slice": mid_w, "axis": 1}
]

num_slices = len(configs)
plt.figure(figsize=(15, 5 * num_slices))

for i, cfg in enumerate(configs):
    s = cfg["slice"]
    axis = cfg["axis"]
    t_name = cfg["title"]
    
    if axis == 0:
        img_slice = image[s, :, :]
        lbl_slice = label[s, :, :]
        out_slice = pred_mask[s, :, :]
    elif axis == 1:
        img_slice = image[:, s, :]
        lbl_slice = label[:, s, :]
        out_slice = pred_mask[:, s, :]
    else:
        img_slice = image[:, :, s]
        lbl_slice = label[:, :, s]
        out_slice = pred_mask[:, :, s]

    plt.subplot(num_slices, 3, 3 * i + 1)
    plt.imshow(out_slice)
    plt.title(f'{t_name} Output - Slice {s}')

    plt.subplot(num_slices, 3, 3 * i + 2)
    plt.imshow(lbl_slice.cpu())
    plt.title(f'{t_name} Label - Slice {s}')

    plt.subplot(num_slices, 3, 3 * i + 3)
    plt.imshow(img_slice.cpu())
    plt.title(f'{t_name} Input - Slice {s}')

plt.tight_layout()
plt.show()