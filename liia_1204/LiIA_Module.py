import os
from copy import copy

import torch
import torch.nn.functional as F
from torch import nn

from .cfg import cfg
from .Wavelet_Conv import WTConv2d
from .haar_downsample import HaarDownsample2d


WCPG_INPUT_SIZE = (256, 384)
DEFAULT_TONE_SHADOW_MIN_SLOPE = 0.65


def luminance(rgb):
    return .299 * rgb[:, :1] + .587 * rgb[:, 1:2] + .114 * rgb[:, 2:3]


def shadow_blend(source_y, enhanced_y, source_mean):
    local_y = F.interpolate(source_mean, size=source_y.shape[-2:], mode='bilinear', align_corners=False)
    # Full protection up to 25% luminance, tapering to zero at 50%.
    darkness = ((.5 - local_y) / .25).clamp(0, 1)
    # Restore only the part of the luminance loss beyond 35% of the input.
    loss = (source_y - enhanced_y).clamp_min(1e-4)
    return darkness * (.65 * source_y - enhanced_y).clamp_min(0) / loss


def protect_local_shadows(image, enhanced):
    """Limit severe luminance loss in neighborhoods that were dark before enhancement."""
    source_y = luminance(image)
    h, w = image.shape[-2:]
    grid = F.adaptive_avg_pool2d(source_y, ((h + 15) // 16, (w + 15) // 16))
    return torch.lerp(enhanced, image, shadow_blend(source_y, luminance(enhanced), grid))


class LearnedShadowGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(nn.Conv2d(4, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1), nn.Sigmoid())

    def features_and_correction(self, image, enhanced):
        source_y, enhanced_y = luminance(image), luminance(enhanced)
        y = torch.cat((source_y, enhanced_y), dim=1)
        h, w = y.shape[-2:]
        values = torch.cat((y, y.square()), dim=1)
        rows, cols = (h + 15) // 16, (w + 15) // 16
        if values.is_cuda and values.requires_grad and torch.are_deterministic_algorithms_enabled():
            # CUDA adaptive pooling has no deterministic backward. Separable averages
            # use the same floor(start) and ceil(end) windows, including overlaps.
            def weights(length, bins):
                idx = torch.arange(length, device=y.device)
                out = torch.arange(bins, device=y.device)[:, None]
                start = out * length // bins
                end = ((out + 1) * length + bins - 1) // bins
                return ((idx >= start) & (idx < end)).to(y.dtype) / (end - start)
            moments = (weights(h, rows) @ values) @ weights(w, cols).T
        else:
            moments = F.adaptive_avg_pool2d(values, (rows, cols))
        means, squares = moments.chunk(2, dim=1)
        std = (squares - means.square()).clamp_min(1e-8).sqrt()
        correction = shadow_blend(source_y, enhanced_y, means[:, :1]) * (image - enhanced)
        return torch.cat((means, std), dim=1), correction

    def strength(self, features, size):
        return F.interpolate(self.predict(features), size=size, mode='bilinear', align_corners=False)

    def forward(self, image, enhanced):
        features, correction = self.features_and_correction(image, enhanced)
        return enhanced + self.strength(features, image.shape[-2:]) * correction


class WCPG(nn.Module):
    def __init__(self, config=None):
        super(WCPG, self).__init__()
        self.cfg = config
        self.trainable = self.cfg.trainable
        self.channels = self.cfg.channels
        self.output_dim = self.cfg.num_filter_parameters

        # Define the layers
        self.conv0 = self._conv_block(3, 2 * self.channels, downsample=True)
        self.conv1 = self._wtconv_block(2 * self.channels, 2 * self.channels, downsample=True)
        self.conv2 = self._wtconv_block(2 * self.channels, 2 * self.channels, downsample=True)

        self.avg_pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.max_pool = nn.MaxPool2d(kernel_size=4, stride=4)
        self.channel_conv = nn.Conv2d(4 * self.channels, self.channels, kernel_size=1)
        self.readout_pool = nn.AvgPool2d(4, 4)
        hidden = int(os.environ.get("LIIA_FC_HIDDEN", "168"))
        self.fc1 = nn.Linear(self.channels * 2 * 3, hidden)
        self.fc2 = nn.Linear(hidden, self.output_dim)

    def _conv_block(self, in_channels, out_channels, kernel_size=3, downsample=False):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=2 if downsample else 1,
                            padding=kernel_size // 2),
                  nn.BatchNorm2d(out_channels),
                  nn.LeakyReLU(negative_slope=0.1)]

        return nn.Sequential(*layers)

    def _wtconv_block(self, in_channels, out_channels, kernel_size=3, wt_level=1, downsample=False):
        if downsample and wt_level == 1:
            conv = HaarDownsample2d(in_channels, out_channels, kernel_size)
        else:
            conv = WTConv2d(in_channels, out_channels, kernel_size=kernel_size,
                            stride=2 if downsample else 1, wt_levels=wt_level)
        layers = [
            conv,
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.1)
        ]

        return nn.Sequential(*layers)

    def forward(self, x):
        # x.shape: 3*256*384

        x = self.conv0(x)
        x = self.conv1(x)  # x.shape: 32*64*96
        x = self.conv2(x)  # x.shape: 32*32*48

        x = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)  # x.shape: 16*8*12
        x = self.readout_pool(self.channel_conv(x))

        x = x.view(x.size(0), -1)  # Flatten the tensor to feed into FC layers
        features = F.leaky_relu(self.fc1(x), negative_slope=0.1)
        filter_features = self.fc2(features)
        return filter_features



class LiIA_Module(nn.Module):

    def __init__(self, config=cfg, channels=None, contrast_shadow_threshold=0.0,
                 tone_shadow_min_slope=DEFAULT_TONE_SHADOW_MIN_SLOPE, adaptive_shadow=False):
        super(LiIA_Module, self).__init__()
        self.cfg = copy(config)
        if not 0 <= contrast_shadow_threshold <= 0.5:
            raise ValueError('contrast_shadow_threshold must be in [0, 0.5]')
        if not 0 <= tone_shadow_min_slope <= 1:
            raise ValueError('tone_shadow_min_slope must be in [0, 1]')
        self.cfg.contrast_shadow_threshold = contrast_shadow_threshold
        self.cfg.tone_shadow_min_slope = tone_shadow_min_slope
        self.adaptive_shadow = adaptive_shadow
        if adaptive_shadow not in (False, True, 'learned'):
            raise ValueError("adaptive_shadow must be False, True or 'learned'")
        if channels is not None:
            if channels < 1:
                raise ValueError('LiIA channel width must be positive')
            self.cfg.channels = channels
        # NOTE: attribute is named CNN_PP to stay compatible with the
        # released checkpoints (the Wavelet Convolution Parameter Generator
        # was called CNN_PP at training time).
        self.CNN_PP = WCPG(config=self.cfg)
        self.shadow_gate = LearnedShadowGate() if adaptive_shadow == 'learned' else None
        self.FG = [x(self.cfg) for x in self.cfg.filters]
        self.mse = nn.MSELoss()

    def _apply_filters(self, feature, params):
        image = feature
        for per_filter in self.FG:
            feature, _ = per_filter.apply(feature, params)
        enhanced = torch.clamp(feature, 0.0, 1.0)
        if self.shadow_gate is not None:
            return self.shadow_gate(image.clamp(0, 1), enhanced)
        if self.adaptive_shadow:
            return protect_local_shadows(image.clamp(0, 1), enhanced)
        return enhanced

    def forward(self, feature):
        """Enhance an NCHW batch or a list of differently sized 1CHW crops."""
        def resize(image):
            return F.interpolate(image, size=WCPG_INPUT_SIZE, mode='bilinear', align_corners=False)

        if isinstance(feature, list):
            # WCPG BatchNorm must still see the whole detector minibatch.
            params = self.CNN_PP(torch.cat([resize(image) for image in feature]))
            return [self._apply_filters(image, p) for image, p in zip(feature, params.split(1))]

        return self._apply_filters(feature, self.CNN_PP(resize(feature)))
