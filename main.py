from src import dataset, model, train, data_utils
import glob
import torch
import os



data_utils.prepare_dataset()
data_dir = "./Task02_Heart"
train_images = sorted(glob.glob(os.path.join(data_dir, "imagesTr", "*/*.nii")))
train_labels = sorted(glob.glob(os.path.join(data_dir, "labelsTr", "*/*.nii")))
data_dicts = [{"image": image_name, "label": label_name} for image_name, label_name in zip(train_images, train_labels)]
train_files, val_files = data_dicts[:-4], data_dicts[-4:]
train_files
device = "cuda" if torch.cuda.is_available() else "cpu"



train_transforms, val_transforms, augm_transforms = dataset.get_transforms()
train_dataset, val_dataset, train_dataloader, val_dataloader = dataset.get_heart_datasets_and_dataloaders(train_files=train_files, val_files=val_files, 
                                                                                                          train_transforms=train_transforms, val_transforms=val_transforms,
                                                                                                          augm_transforms=augm_transforms)

model1, loss_fn, optimizer, early_stopper = model.UNet_model(device=device)

learned_model = train.train_model(device=device, model= model1, train_loader=train_dataloader, train_ds=train_dataset, 
                                  val_loader=val_dataloader, loss_function=loss_fn, optimizer=optimizer, early_stopper=early_stopper)

torch.save(learned_model, "./models/model1.pth")