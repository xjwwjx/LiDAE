"""Spatial gain on the frozen fifth filter. The original shadow gate stays downstream."""
import torch
import torch.nn.functional as F
from torch import nn
from .LiIA_Module import LiIA_Module, WCPG_INPUT_SIZE, luminance


class ContrastGateLiIA(LiIA_Module):
    def __init__(self):
        super().__init__(channels=96, adaptive_shadow='learned')
        self.requires_grad_(False)
        self.restore = nn.Parameter(torch.zeros(2, 2, 2))
        self.eval()

    def filter_outputs(self, x, params):
        tone = x
        for filt in self.FG[:-1]:
            tone, _ = filt.apply(tone, params)
        contrast, _ = self.FG[-1].apply(tone, params)
        return tone, contrast

    def stages(self, x):
        small = F.interpolate(x, size=WCPG_INPUT_SIZE, mode='bilinear', align_corners=False)
        return self.filter_outputs(x, self.CNN_PP(small))

    def features(self, x, tone, contrast):
        yi, yt, yc = [luminance(z.clamp(0, 1)) for z in (x, tone, contrast)]
        local = F.avg_pool2d(yi, 16, 16, ceil_mode=True, count_include_pad=False)
        local = F.interpolate(local, size=yi.shape[-2:], mode='bilinear', align_corners=False)
        fade = ((.50 - yt) / .25).clamp(0, 1)
        mask = fade.square() * (3 - 2 * fade) * (yt > yc)
        return (2*yt).clamp(0,1), (2*(yi-yt)).clamp(0,1), (2*local).clamp(0,1), mask

    def finish(self, x, tone, contrast, mask, amount):
        mixed = contrast + amount * mask * (tone - contrast)
        return self.shadow_gate(x.clamp(0,1), mixed.clamp(0,1))

    def _apply_filters(self, x, params):
        tone, contrast = self.filter_outputs(x, params)
        a,b,c,mask = self.features(x,tone,contrast)
        w = self.restore.clamp(0,1)
        at_a = [torch.lerp(torch.lerp(w[i,0,0],w[i,0,1],c),
                           torch.lerp(w[i,1,0],w[i,1,1],c),b) for i in range(2)]
        return self.finish(x,tone,contrast,mask,torch.lerp(at_a[0],at_a[1],a))
