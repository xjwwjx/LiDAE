import torch
import torch.nn.functional as F
import math


def rgb2lum(image):
    return (0.27 * image[:, 0:1] + 0.67 * image[:, 1:2]
            + 0.06 * image[:, 2:3])


def lrelu(x, leak=0.2):
    f1 = 0.5 * (1 + leak)
    f2 = 0.5 * (1 - leak)
    return f1 * x + f2 * torch.abs(x)


def lerp(a, b, l):
    return (1 - l) * a + l * b


def tanh_range(left, right, initial=None):
    bias = 0.0 if initial is None else math.atanh(2 * (initial - left) / (right - left) - 1)

    def activation(x):
        return left + (right - left) * (0.5 * torch.tanh(x + bias) + 0.5)

    return activation


def DarkChannel(im):
    """
    适用于PyTorch张量的暗通道计算
    输入参数：
        im - 形状为 (B, C, H, W) 的浮点型张量，取值范围[0,1]
    返回值：
        dc - 形状为 (B, 1, H, W) 的暗通道图
    """
    # 沿通道维度取最小值（假设输入为RGB顺序）
    dc, _ = torch.min(im, dim=1, keepdim=True)  # dim=1对应通道维度
    return dc

def AtmLight(im):
    """
    PyTorch版本大气光估计
    参数：
        im - 输入图像张量 (B, C, H, W)
        dark - 暗通道张量 (B, 1, H, W)
    返回：
        A - 大气光估计 (B, C)
    """
    B, C, H, W = im.shape
    # Only the spatial indices are used to gather candidate pixels.
    dark = im.amin(dim=1, keepdim=True)
    dark_flat = dark.view(B, 1, -1)
    im_flat = im.contiguous().view(B, C, -1)
    _, indices = torch.topk(dark_flat, k=max(math.floor(H * W / 1000), 1), dim=2)
    expanded_indices = indices.expand(-1, C, -1)
    # 收集对应像素值
    selected_pixels = torch.gather(im_flat, dim=2, index=expanded_indices)
    return selected_pixels.mean(dim=2).unsqueeze(-1).unsqueeze(-1)

def DarkIcA(im, Atm):
    """
    PyTorch版本暗通道归一化计算
    参数：
        im - 输入图像张量，形状为 (B, C, H, W)
        A - 大气光张量，形状为 (B, C)
    返回：
        dark_ica - 归一化后的暗通道，形状为 (B, 1, H, W)
    """
    # 添加极小值防止除零错误
    im_normalized = im / Atm.clamp_min(1e-6)
    # 计算归一化后的暗通道
    dark_ica = DarkChannel(im_normalized)

    return dark_ica


class Filter:

    def __init__(self, cfg):
        self.cfg = cfg
        # self.height, self.width, self.channels = list(map(int, net.get_shape()[1:]))

        # Specified in child classes
        self.begin_filter_parameter = None
        self.num_filter_parameters = None
        self.short_name = None
        self.filter_parameters = None

    def get_short_name(self):
        assert self.short_name
        return self.short_name

    def get_num_filter_parameters(self):
        assert self.num_filter_parameters
        return self.num_filter_parameters

    def get_begin_filter_parameter(self):
        return self.begin_filter_parameter

    def extract_parameters(self, features):
        return features[:,
               self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())]

    # Should be implemented in child classes
    def filter_param_regressor(self, features):
        assert False

    def process(self, img, param):
        assert False

    # Apply the whole filter with masking
    def apply(self, img, img_features=None, specified_parameter=None):
        assert (img_features is None) ^ (specified_parameter is None)
        if img_features is not None:
            filter_features = self.extract_parameters(img_features)
            filter_parameters = self.filter_param_regressor(filter_features)
        else:
            filter_parameters = specified_parameter

        low_res_output = self.process(img, filter_parameters)

        return low_res_output, filter_parameters

class UsmFilter(Filter):

    def __init__(self, cfg):
        super().__init__(cfg)
        self.short_name = 'UF'
        self.begin_filter_parameter = cfg.usm_begin_param
        self.num_filter_parameters = 1
        self.sigma = 4  # 可调整的模糊强度参数
        self._kernels = {}

    def filter_param_regressor(self, features):
        return tanh_range(*self.cfg.usm_range)(features)

    def make_gaussian_1d_kernel(self, sigma, device):
        """生成一维高斯核"""
        radius = 3 * sigma  # 覆盖99.7%能量
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel = kernel / kernel.sum()  # 归一化
        return kernel.view(1, 1, 1, -1)  # [1,1,1,kernel_size]

    def process(self, img, param):
        """
        Args:
            img: 输入图像 tensor，形状 [B,C,H,W]
            param: 锐化强度参数 tensor，形状 [B,1]
        Returns:
            img_out: 锐化后的图像 [B,C,H,W]
        """
        # 生成一维高斯核
        key = (img.device, img.dtype, img.shape[1], self.sigma)
        kernel_1d = self._kernels.get(key)
        if kernel_1d is None:
            with torch.inference_mode(False):
                kernel_1d = self.make_gaussian_1d_kernel(self.sigma, img.device).to(img.dtype)
                kernel_1d = kernel_1d.repeat(img.shape[1], 1, 1, 1)
            self._kernels[key] = kernel_1d

        # Explicit replication also supports deterministic CUDA backward on torch 2.1.
        radius = kernel_1d.shape[-1] // 2
        horizontal = torch.cat((img[..., :1].expand(-1, -1, -1, radius),
                                img, img[..., -1:].expand(-1, -1, -1, radius)), dim=3)
        blurred_h = F.conv2d(horizontal, kernel_1d, groups=img.shape[1])
        vertical = torch.cat((blurred_h[:, :, :1].expand(-1, -1, radius, -1),
                              blurred_h, blurred_h[:, :, -1:].expand(-1, -1, radius, -1)), dim=2)
        blurred = F.conv2d(vertical, kernel_1d.transpose(-1, -2), groups=img.shape[1])

        # 锐化处理
        param = param.view(-1, 1, 1, 1)  # 扩展维度 [B,1,1,1]
        img_out = img + (img - blurred) * param

        return img_out


class DefogFilter(Filter): #Defog_param is in [Defog_range]

    def __init__(self,  cfg):
        Filter.__init__(self,  cfg)
        self.short_name = 'DF'
        self.begin_filter_parameter = cfg.defog_begin_param
        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):
        return tanh_range(*self.cfg.defog_range)(features)

    def process(self, img, param):
        # 输入维度验证
        assert img.dim() == 4, "Input image must be 4D tensor (B, C, H, W)"
        assert param.dim() == 2 and param.shape[1] == 1, "Param must be (B, 1)"

        # 批处理计算各分量
        defog_A = AtmLight(img)
        IcA = DarkIcA(img, defog_A)
        tx_clamped = (1 - param.view(-1, 1, 1, 1) * IcA).clamp(0.1, 0.99)
        numerator = img - defog_A * (1 - tx_clamped)  # 改进公式
        result = numerator / tx_clamped

        return result

class GammaFilter(Filter):  # gamma_param is in [-gamma_range, gamma_range]

    def __init__(self, cfg):
        Filter.__init__(self, cfg)
        self.short_name = 'G'
        self.begin_filter_parameter = cfg.gamma_begin_param
        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):
        return torch.exp(math.log(self.cfg.gamma_range) * torch.tanh(features))

    def process(self, img, param):
        return img.clamp_min(0.0001).pow(param.view(-1, 1, 1, 1))


class ImprovedWhiteBalanceFilter(Filter):

    def __init__(self, cfg):
        Filter.__init__(self, cfg)
        self.short_name = 'W'
        self.channels = 3
        self.begin_filter_parameter = cfg.wb_begin_param
        self.num_filter_parameters = 3

    def filter_param_regressor(self, features):
        log_wb_range = 0.5
        mask = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32, device=features.device)

        masked_features = features * mask  # shape remains (B, 3, H, W)

        scaled_features = torch.tanh(masked_features) * log_wb_range
        color_scaling = torch.exp(scaled_features)

        weights = torch.tensor([0.27, 0.67, 0.06], device=features.device)

        luminance = torch.sum(color_scaling * weights, dim=1, keepdim=True)
        color_scaling = color_scaling / (luminance + 1e-5)

        return color_scaling

    def process(self, img, param):
        param = param.unsqueeze(-1).unsqueeze(-1)
        return img * param


class ToneFilter(Filter):

    def __init__(self, cfg):
        Filter.__init__(self, cfg)
        self.curve_steps = 8
        self.short_name = 'T'
        self.begin_filter_parameter = cfg.tone_begin_param

        self.num_filter_parameters = 8

    def filter_param_regressor(self, features):
        tone_curve = features.view(-1, 1, self.cfg.curve_steps)[:, None, None, :]
        return tanh_range(*self.cfg.tone_curve_range)(tone_curve)

    def process(self, img, param):
        steps = self.cfg.curve_steps
        weights = param.reshape(-1, steps)
        floor = getattr(self.cfg, 'tone_shadow_min_slope', 0.0)
        if floor:
            # Segment slope = segment weight / mean weight. Preserve total weight
            # so normalization cannot undo the floor, and white still maps to white.
            total = weights.sum(dim=1, keepdim=True)
            low = torch.maximum(weights[:, :2], floor * total / steps)
            high = weights[:, 2:]
            high = high * ((total - low.sum(dim=1, keepdim=True)) / high.sum(dim=1, keepdim=True))
            weights = torch.cat((low, high), dim=1)
        bounds = torch.arange(steps + 1, device=weights.device)
        preceding = bounds[:, None] > bounds[:steps]
        cumulative = (weights[:, None, :] * preceding).sum(dim=-1)
        positions = img.clamp(0, 1) * steps
        segment = positions.long().clamp_max(steps - 1)
        indices = segment.flatten(1)
        full_segments = cumulative.gather(1, indices).reshape_as(img)
        active_weight = weights.gather(1, indices).reshape_as(img)
        summed_weights = cumulative[:, -1:].reshape(-1, 1, 1, 1).clamp_min(1e-6)
        return (full_segments + (positions - segment) * active_weight) / summed_weights

class ContrastFilter(Filter):

    def __init__(self, cfg):
        Filter.__init__(self, cfg)
        self.short_name = 'Ct'
        self.begin_filter_parameter = cfg.contrast_begin_param

        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):
        # return tf.sigmoid(features)
        return torch.tanh(features)

    def process(self, img, param):
        # 获取输入 img 的设备，确保常量与 img 在相同设备上
        luminance = rgb2lum(img).clamp(0, 1)
        contrast_lum = -torch.cos(math.pi * luminance) * 0.5 + 0.5
        # 计算对比度图像
        contrast_image = img / (luminance + 1e-6) * contrast_lum
        strength = param.unsqueeze(-1).unsqueeze(-1)
        threshold = getattr(self.cfg, 'contrast_shadow_threshold', 0.0)
        if threshold:
            # Fade positive contrast smoothly to zero towards black. Negative
            # strengths lift shadows, so keep their predicted response intact.
            u = (luminance / threshold).clamp(0, 1)
            smooth = u.square() * (3 - 2 * u)
            strength = torch.where(strength > 0, strength * smooth, strength)
        return lerp(img, contrast_image, strength)
