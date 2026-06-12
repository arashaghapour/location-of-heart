import torch

from monai.networks.nets import UNet
from monai.networks.layers import Norm

from monai.losses import DiceCELoss


class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

def UNet_model(device):
    model = UNet(
        spatial_dims=3,
        in_channels=1, 
        out_channels=2, 
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        dropout =0.2,
        norm=Norm.BATCH,
    ).to(device)
    loss_function = DiceCELoss(to_onehot_y=True, softmax = True)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, amsgrad = True)
    early_stopper = EarlyStopper(patience=3, min_delta=0.3)
    return model, loss_function, optimizer, early_stopper