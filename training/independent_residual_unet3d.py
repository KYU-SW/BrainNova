
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock3D(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            3,
            padding=1,
            bias=False
        )

        self.norm1 = nn.GroupNorm(
            4,
            out_channels
        )

        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            3,
            padding=1,
            bias=False
        )

        self.norm2 = nn.GroupNorm(
            4,
            out_channels
        )

        self.skip = (

            nn.Identity()

            if in_channels == out_channels

            else nn.Conv3d(
                in_channels,
                out_channels,
                1,
                bias=False
            )

        )

    def forward(self, x):

        residual = self.skip(x)

        x = F.silu(
            self.norm1(
                self.conv1(x)
            )
        )

        x = self.norm2(
            self.conv2(x)
        )

        return F.silu(
            x + residual
        )


class DownBlock3D(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.down = nn.Conv3d(

            in_channels,

            out_channels,

            kernel_size=2,

            stride=2,

            bias=False

        )

        self.block = ResidualBlock3D(

            out_channels,

            out_channels

        )

    def forward(self, x):

        return self.block(
            self.down(x)
        )


class UpBlock3D(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.project = nn.Conv3d(

            in_channels,

            out_channels,

            1,

            bias=False

        )

        self.block = ResidualBlock3D(

            out_channels + skip_channels,

            out_channels

        )

    def forward(self, x, skip):

        x = F.interpolate(

            x,

            size=skip.shape[2:],

            mode="trilinear",

            align_corners=False

        )

        x = self.project(x)

        x = torch.cat(
            [x, skip],
            dim=1
        )

        return self.block(x)


class IndependentResidualUNet3D(nn.Module):

    def __init__(
        self,
        in_channels=16,
        base=16
    ):

        super().__init__()

        self.enc0 = ResidualBlock3D(
            in_channels,
            base
        )

        self.enc1 = DownBlock3D(
            base,
            base * 2
        )

        self.enc2 = DownBlock3D(
            base * 2,
            base * 4
        )

        self.enc3 = DownBlock3D(
            base * 4,
            base * 8
        )

        self.bottleneck = ResidualBlock3D(

            base * 8,

            base * 8

        )

        self.dec2 = UpBlock3D(

            base * 8,

            base * 4,

            base * 4

        )

        self.dec1 = UpBlock3D(

            base * 4,

            base * 2,

            base * 2

        )

        self.dec0 = UpBlock3D(

            base * 2,

            base,

            base

        )

        self.head = nn.Conv3d(

            base,

            1,

            kernel_size=1

        )

        # Auxiliary supervision

        self.aux_head = nn.Conv3d(

            base * 2,

            1,

            kernel_size=1

        )

        nn.init.constant_(
            self.head.bias,
            -2.0
        )

        nn.init.constant_(
            self.aux_head.bias,
            -2.0
        )

    def forward(self, x):

        e0 = self.enc0(x)

        e1 = self.enc1(e0)

        e2 = self.enc2(e1)

        e3 = self.enc3(e2)

        b = self.bottleneck(e3)

        d2 = self.dec2(b, e2)

        d1 = self.dec1(d2, e1)

        d0 = self.dec0(d1, e0)

        logits = self.head(d0)

        aux_logits = self.aux_head(d1)

        return {

            "logits": logits,

            "aux_logits": aux_logits

        }
