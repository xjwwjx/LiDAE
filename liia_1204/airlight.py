import torch
from torch import nn
from torch.nn import functional as F
from .three_band import ThreeBandLiIA
from .FG import AtmLight, DarkIcA

class AirlightLiIA(ThreeBandLiIA):
    def __init__(self, local):
        super().__init__()
        self.shadow_gate = None
        self.adaptive_shadow = False
        self.airlight_head = None
        self.strength_head = nn.Linear(16, 2)
        nn.init.zeros_(self.strength_head.weight)
        nn.init.zeros_(self.strength_head.bias)
        if local:
            self.airlight_head = nn.Sequential(nn.Conv2d(6, 12, 3, padding=1, padding_mode='replicate'),
                                               nn.SiLU(), nn.Conv2d(12, 3, 1))
            nn.init.zeros_(self.airlight_head[-1].weight)
            nn.init.zeros_(self.airlight_head[-1].bias)

    def filter_outputs(self, x, params):
        if self.airlight_head is None:
            return super().filter_outputs(x, params)
        global_a = AtmLight(x)
        coarse = F.adaptive_avg_pool2d(x, (8, 12))
        features = torch.cat((coarse, global_a.expand_as(coarse)), dim=1)
        offset = .20 * self.airlight_head(features).tanh()
        delta = F.interpolate(offset, x.shape[-2:], mode='bilinear', align_corners=False)
        airlight = (global_a + delta).clamp(0, 1)
        filt = self.FG[0]
        omega = filt.filter_param_regressor(filt.extract_parameters(params))[:, :, None, None]
        transmission = (1 - omega * DarkIcA(x, airlight)).clamp(.1, .99)
        tone = (x - airlight * (1-transmission)) / transmission
        luminance = (coarse[:, 0] * .27 + coarse[:, 1] * .67 + coarse[:, 2] * .06).mean((1, 2))
        # Initial exposure response goes from identity at 0.15 to full filtering at 0.45.
        exposure = (luminance[:, None] - .15) / .30
        strengths = (exposure + .5 * self.strength_head(params).tanh()).clamp(0, 1)
        tone = torch.lerp(x, tone, strengths[:, 0, None, None, None])
        for filt in self.FG[1:-1]:
            changed, _ = filt.apply(tone, params)
            if type(filt).__name__ == 'GammaFilter':
                tone = torch.lerp(tone, changed, strengths[:, 1, None, None, None])
            else:
                tone = changed
        contrast, _ = self.FG[-1].apply(tone, params)
        return tone, contrast

    def finish(self, x, tone, contrast, mask, amount):
        return (contrast + amount * mask * (tone - contrast)).clamp(0, 1)
