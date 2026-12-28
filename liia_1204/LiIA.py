import torch
from torch import nn

from .LiIA_Module import DEFAULT_TONE_SHADOW_MIN_SLOPE, LiIA_Module


class LiIA(nn.Module):
    """Lightweight Image Adaptive (LiIA) dehazing/enhancement wrapper.

    """

    def __init__(self, init_cfg=None, mean=None, std=None, input_color='rgb', channels=None,
                 contrast_shadow_threshold=0.0, tone_shadow_min_slope=DEFAULT_TONE_SHADOW_MIN_SLOPE,
                 adaptive_shadow=False):
        super().__init__()
        if input_color not in ('rgb', 'bgr'):
            raise ValueError(f'Unsupported LiIA input color order: {input_color}')
        self.input_color = input_color
        self.register_buffer('mean', torch.tensor(mean).view(-1, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(std).view(-1, 1, 1), persistent=False)
        self.IA_Module = LiIA_Module(channels=channels,
                                     contrast_shadow_threshold=contrast_shadow_threshold,
                                     tone_shadow_min_slope=tone_shadow_min_slope,
                                     adaptive_shadow=adaptive_shadow)

        if init_cfg is not None:
            checkpoint = init_cfg.get('checkpoint') if isinstance(
                init_cfg, dict) else getattr(init_cfg, 'checkpoint', None)
            if checkpoint is not None:
                state = torch.load(checkpoint, map_location='cpu', weights_only=True)
                self.IA_Module.load_state_dict(state)

    def _to_rgb(self, img):
        img = (img * self.std + self.mean) / 255.0
        return img.flip(1) if self.input_color == 'bgr' else img

    def _from_rgb(self, img):
        if self.input_color == 'bgr':
            img = img.flip(1)
        return (img * 255.0 - self.mean) / self.std

    def forward(self, img, img_shapes=None):
        """Enhance valid top-left image regions and preserve detector padding verbatim."""
        if img_shapes is None:
            return self._from_rgb(self.IA_Module(self._to_rgb(img)))

        height, width = img.shape[-2:]
        if len(img_shapes) != img.shape[0] or any(
                not (0 < h <= height and 0 < w <= width) for h, w in img_shapes):
            raise ValueError(f'Invalid image shapes {img_shapes} for batch {tuple(img.shape)}')

        h, w = img_shapes[0]
        if all(shape == (h, w) for shape in img_shapes):
            enhanced = self._from_rgb(self.IA_Module(self._to_rgb(img[..., :h, :w])))
            if (h, w) == (height, width):
                return enhanced
            output = img.clone()
            output[..., :h, :w] = enhanced
            return output

        crops = [self._to_rgb(img[i:i + 1, :, :h, :w]) for i, (h, w) in enumerate(img_shapes)]
        output = img.clone()
        for i, enhanced in enumerate(self.IA_Module(crops)):
            h, w = img_shapes[i]
            output[i:i + 1, :, :h, :w] = self._from_rgb(enhanced)
        return output
