# model.py
import torch
from monai.networks.nets import UNet, BasicUNetPlusPlus
from monai.networks.layers import Norm

def get_unet_model(input_channels=1, out_channels=1):
    model = UNet(
        spatial_dims=2,
        in_channels=input_channels,
        out_channels=out_channels,
        channels=(32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        norm=Norm.BATCH,
    )
    return model

def get_unetpp_model(input_channels=1, out_channels=1):
    model = BasicUNetPlusPlus(
        spatial_dims=2,
        in_channels=input_channels,
        out_channels=out_channels,
        features=(16, 32, 64, 128, 256, 512)
    )
    return model
