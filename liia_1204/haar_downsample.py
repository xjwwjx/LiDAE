import torch
import torch.nn.functional as F

from .Wavelet_Conv import WTConv2d, wavelet_transform


class HaarDownsample2d(WTConv2d):
    """One db1 level with stride two, keeping only the even/even synthesis phase."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__(in_channels, out_channels, kernel_size=kernel_size,
                         stride=2, wt_levels=1, wt_type="db1")

    def forward(self, x):
        if x.dtype != torch.float32 or torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
            return super().forward(x)
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, width % 2, 0, height % 2)) if height % 2 or width % 2 else x
        bands = wavelet_transform(padded, self.wt_filter)
        filtered = self.wavelet_scale[0](self.wavelet_convs[0](bands.flatten(1, 2))).reshape_as(bands)
        # With a 2x2 kernel at stride two, neighbouring cells never overlap.
        taps = self.iwt_filter[:, 0, 0, 0].reshape(1, self.in_channels, 4, 1, 1)
        wavelet = (filtered * taps).sum(dim=2)
        base = self.base_scale(self.base_conv(x))
        return base[:, :, ::2, ::2] + wavelet
