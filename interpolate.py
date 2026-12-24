"""Offline, single-GPU frame interpolation for upscale. Inputs are limited-range I420."""
import sys
from pathlib import Path
from fractions import Fraction

ROOT = Path(__file__).resolve().parent

def report(f, message):
    print(f"progress={f:.6f} {message}", flush=True)


def main():
    method, src, out, w, h, rate, target, count, matrix = sys.argv[1:]
    w, h, count = int(w), int(h), int(count)
    step = Fraction(rate) / Fraction(target)
    title = {"rife":"RIFE 4.26", "speed":"SPEED"}[method]
    report(0,f"正在載入 {title}…")
    import numpy as np
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    if not torch.cuda.is_available():
        raise RuntimeError("未偵測到 CUDA 顯卡。可改用 FFmpeg 補幀。")
    torch.set_num_threads(3)
    torch.manual_seed(42)
    if method=="rife":
        from ifnet import IFNet
        model=IFNet()
        weights={key.replace('blocks.','block'):v for key,v in load_file(ROOT/'models/rife.safetensors').items()}
        model.load_state_dict(weights, strict=True)
        model.half()
        divisor = 4 if max(h,w)>5120 else 2 if max(h,w)>2560 else 1
        scales=[n*divisor for n in (16,8,4,2,1)]
        multiple = 64*divisor
        def predict(a,b,t):
            pad=(0,(-w)%multiple,0,(-h)%multiple)
            frames=F.pad(torch.cat((a,b)).half(),pad)
            return model(frames[:1],frames[1:],t,scales)[:,:,:h,:w].float()
    else:
        if step != Fraction(1,2):
            raise ValueError("SPEED 僅支援兩倍幀率。")
        from speed_vfi import SpeedDiT
        model=SpeedDiT()
        model.load_state_dict(load_file(ROOT/'models/speed.safetensors'),strict=True)
        ts=torch.tensor([1000.],device="cuda")
        def predict(a,b,t):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result=model(torch.randn_like(a),torch.cat((a,b))*2-1,ts)
            return result.float()*.5+.5
    model=model.eval().requires_grad_(False).cuda()
    kr,kb=(.2126,.0722) if matrix=="bt709" else (.299,.114)
    kg=1-kr-kb
    n=w*h
    frames=np.memmap(src,mode="r",dtype=np.uint8).reshape(-1,n*3//2)
    def decode(i):
        raw=torch.from_numpy(frames[i].copy()).to('cuda',dtype=torch.float32)
        y=(raw[:n].view(h,w)-16)/219
        u,v=F.interpolate((raw[n:].view(1,2,h//2,w//2)-128)/224,scale_factor=2,
                          mode="bilinear",align_corners=False)[0]
        red=y+(2-2*kr)*v
        blue=y+(2-2*kb)*u
        green=(y-kr*red-kb*blue)/kg
        return torch.stack([red,green,blue]).unsqueeze(0).clamp_(0,1)
    def encode(rgb):
        red,green,blue=rgb[0].clamp(0,1)
        y=kr*red+kg*green+kb*blue
        uv=torch.stack([(blue-y)/(2-2*kb),(red-y)/(2-2*kr)])
        planes=torch.cat([(16+219*y).flatten(),(128+224*F.avg_pool2d(uv,2)).flatten()])
        return planes.round_().byte().cpu().numpy()
    report(.01, f"{title} 已載入　{torch.cuda.get_device_name(0)}")
    cache={}
    cuts=0
    with torch.inference_mode(),open(out,'xb') as dst:
        for j in range(count):
            idx,rem=divmod(j*step.numerator,step.denominator)
            if rem==0 or idx>=len(frames)-1:
                dst.write(frames[min(idx,len(frames)-1)])
            else:
                cache={k:v for k,v in cache.items() if k>=idx}
                for k in (idx,idx+1):
                    if k not in cache:
                        cache[k]=decode(k)
                a,b=cache[idx],cache[idx+1]
                # Hold the closest source frame across abrupt cuts, never morph unrelated shots.
                delta=(a[:,:,::8,::8]-b[:,:,::8,::8]).abs().mean().item()
                t=rem/step.denominator
                if delta>.32 or delta<.0005:
                    dst.write(frames[idx+int(t>=.5)])
                    cuts+=1
                else:
                    rgb=predict(a,b,t)
                    if not torch.isfinite(rgb).all().item():
                        raise RuntimeError("模型回傳無效像素，取消匯出。")
                    dst.write(encode(rgb))
            if j%max(1,count//60)==0:
                report((j+1)/count,f"{title} 補幀　{j+1}/{count}")
    report(1,f"{title} 顯存峰值 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB　切鏡或靜止略過 {cuts} 幀")

if __name__=="__main__":
    main()

