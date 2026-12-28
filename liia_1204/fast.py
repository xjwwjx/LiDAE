"""Batch-one FP32 inference on a dedicated, eval-only 12-04-v1 model.
Call install AFTER loading the final weights. Do not use concurrently on multiple
streams. Capture outside other CUDA graphs. No change to the FCOS detection head.
"""
from pathlib import Path
import ctypes as ct
import torch
import torch.nn.functional as fn

@torch.no_grad()
def install(front):
    if front.training:
        raise ValueError("Call eval() before installing the FP32 path")
    if getattr(front,"_liia_fast",False):
        raise RuntimeError("Already installed")
    if not front.mean.is_cuda or front.mean.device.index != torch.cuda.current_device():
        raise ValueError("Move the model to the current CUDA device first")
    if torch.is_autocast_enabled():
        raise ValueError("Disable autocast before graph capture")
    here=Path(__file__).resolve().parent
    lib=ct.CDLL(str(here/"fusion.so"))
    lib.run.argtypes=[ct.c_void_p]*10+[ct.c_int,ct.c_void_p]
    from .FG import AtmLight
    mod=front.IA_Module
    assert type(mod).__name__=='AirlightLiIA' and len(mod.FG)==5

    mask=torch.tensor([[0.,1.,1.]],device='cuda')
    coeff=torch.tensor([.27,.67,.06],device='cuda')
    ar=torch.arange(9,device='cuda')
    preceding=ar[:,None]>ar[:8]
    def controls(coarse,ga,p):
        offset=.20*mod.airlight_head(torch.cat((coarse,ga.expand_as(coarse)),1)).tanh()

        lum=(coarse[:,0]*.27+coarse[:,1]*.67+coarse[:,2]*.06).mean((1,2))
        strengths=((lum[:,None]-.15)/.30+.5*mod.strength_head(p).tanh()).clamp(0,1)
        def param(k):
            f=mod.FG[k]
            return f.filter_param_regressor(f.extract_parameters(p))
        wb=torch.exp(torch.tanh(mod.FG[1].extract_parameters(p)*mask)*.5)
        wb=wb/((wb*coeff).sum(1,keepdim=True)+1e-5)
        w=param(3).reshape(1,8)
        floor=mod.FG[3].cfg.tone_shadow_min_slope
        if floor:
            total=w.sum(1,keepdim=True)
            low=torch.maximum(w[:,:2],floor*total/8)
            high=w[:,2:]
            w=torch.cat((low,high*((total-low.sum(1,keepdim=True))/high.sum(1,keepdim=True))),1)
        c=(w[:,None,:]*preceding).sum(-1)
        return offset,param(0),strengths,wb,param(2),w,c
    def fused(x,p):
        if x.dtype != torch.float32 or x.ndim != 4 or x.shape[:2] != (1,3) or x.device != mask.device or torch.is_grad_enabled():
            raise ValueError("Expected one FP32 CUDA image on the capture device, with gradients off")
        ga=AtmLight(x)
        coarse=fn.adaptive_avg_pool2d(x,(8,12))
        offset,omega,strengths,wb,gamma,w,c=ctrl(coarse,ga,p)
        delta=fn.interpolate(offset,x.shape[-2:],mode='bilinear',align_corners=False)
        y=torch.empty_like(x,memory_format=torch.contiguous_format)
        args=[z.contiguous() for z in (x,delta,ga,omega,strengths,wb,gamma,w,c,y)]
        if any(z.dtype != torch.float32 or z.device != mask.device for z in args):
            raise ValueError("Disable autocast and keep all tensors on the capture device")
        err=lib.run(*(a.data_ptr() for a in args),x.numel()//3,torch.cuda.current_stream().cuda_stream)
        if err:raise RuntimeError(err)
        return y

    front.disable_contrast()
    assert front.input_color in ('rgb','bgr') and front.mean.dtype==torch.float32 and (front.std>0).all()
    net=mod.CNN_PP
    stdforward=net.forward
    def graph(f,*inputs):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):f(*inputs)
        torch.cuda.current_stream().wait_stream(stream)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):out=f(*inputs)
        def replay(*data):
            for buf,val in zip(inputs,data):
                if val.shape != buf.shape:
                    raise ValueError("Expected batch size one and fixed graph input shapes")
                buf.copy_(val)
            g.replay()
            return out
        # Keep captured constants alive as long as the graph holds their device pointers.
        replay.owner=f
        return replay
    def zeros(*dims):return torch.zeros((1,*dims),device='cuda')
    wcpg=graph(stdforward,zeros(3,256,384))
    params_graph=graph(controls,zeros(3,8,12),zeros(3,1,1),zeros(16))
    ctrl=params_graph
    net.forward=wcpg
    mod._apply_filters=fused
    front._liia_fast="V4"
    return front
