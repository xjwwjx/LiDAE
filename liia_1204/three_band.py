"""LiIA-2026-12-03-v1. Three WCPG predictions control the existing contrast curve."""
import torch
from .contrast_gate import ContrastGateLiIA
from .FG import ContrastFilter, rgb2lum, lerp


def smooth_transition(y, low, high):
    t = ((y - low) / (high - low)).clamp(0, 1)
    return t.square() * (3 - 2 * t)


class ThreeBandContrast(ContrastFilter):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.num_filter_parameters = 3

    def process(self, image, parameters):
        y = rgb2lum(image).clamp(0, 1)
        shadow, middle, highlight = parameters[:, :, None, None].split(1, dim=1)
        strength = torch.lerp(shadow, middle, smooth_transition(y, .20, .30))
        strength = torch.lerp(strength, highlight, smooth_transition(y, .55, .65))
        curve = super().process(image, torch.ones_like(parameters[:, :1]))
        return lerp(image, curve, strength)


class ThreeBandLiIA(ContrastGateLiIA):
    def __init__(self):
        super().__init__()
        assert self.cfg.contrast_shadow_threshold == 0 and self.cfg.contrast_begin_param == 13
        assert self.CNN_PP.fc2.out_features == 16 and isinstance(self.FG[-1], ContrastFilter)
        self.FG[-1] = ThreeBandContrast(self.cfg)

    def initialize_from_v10(self, state):
        self.load_state_dict(state, strict=True)
        with torch.no_grad():
            for value in (self.CNN_PP.fc2.weight, self.CNN_PP.fc2.bias):
                value[14:16].copy_(value[13:14].expand_as(value[14:16]))
