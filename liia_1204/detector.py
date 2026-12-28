import torch
from .LiIA import LiIA
from .airlight import AirlightLiIA


class LiIA1204(LiIA):
    """12-04-v1 detector front end. Load an inner-module state dict before joint training."""

    def __init__(self, init_cfg=None, channels=96, **kwargs):
        if channels != 96:
            raise ValueError('12-04-v1 requires 96 channels')
        kwargs.setdefault('mean', [0.] * 3)
        kwargs.setdefault('std', [255.] * 3)
        super().__init__(channels=channels, adaptive_shadow='learned', **kwargs)
        learned = {n for n, p in self.IA_Module.named_parameters() if p.requires_grad}
        with torch.random.fork_rng(devices=[]):
            self.IA_Module = AirlightLiIA(True)
        for name, param in self.IA_Module.named_parameters():
            param.requires_grad_(name in learned or name == 'restore' or name.startswith(('airlight_head.', 'strength_head.')))
        self.IA_Module.train(self.training)
        if init_cfg is not None:
            state = torch.load(init_cfg['checkpoint'], map_location='cpu', weights_only=True)
            self.IA_Module.load_state_dict(state, strict=True)

    def disable_contrast(self):
        if self.training:
            raise RuntimeError('Call eval() first and use a dedicated inference model.')
        self.IA_Module.FG[-1].apply = lambda tone, params: (tone, None)
        return self
