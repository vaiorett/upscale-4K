"""Offline diagnostic suite. Run with temporal/.venv/bin/python -B check_detail.py."""
from pathlib import Path
import tempfile
import threading
from fractions import Fraction
from dataclasses import replace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
import numpy as np
import engine
from detail import refine
from temporal import worker


def ff(*args):
    return sp.check_output(["ffmpeg","-nostdin","-v","error",*map(str,args)])


def filters():
    for code in (16, 32, 128, 235):
        y = np.full((260, 530), code, dtype=np.uint8)
        assert np.array_equal(refine(y,y.shape,1.42),y)
    y[:,265:] = 16
    contrast = refine(y, y.shape, 1.42)
    assert np.array_equal(contrast,y)
    x=np.random.default_rng(165).integers(16,236,size=(782,1130),dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for dest in [x.shape,(590,912)]:
            out=refine(x,dest,1.42,pool)
            assert np.array_equal(out,refine(x,dest,1.42)), "strip seam"
            assert out.min()>=16 and out.max()<=235
    print("PASS  Flat fields, hard edge and parallel restoration", flush=True)


def tiles():
    worker.np=np
    for w,h in ((5120,2880),(2880,5120),(3840,2160),(1920,1080),(2160,2160)):
        for mh,mw in [(1184,1920),(1088,1056),(704,1024),(512,704),(384,512)]:
            if w<h:
                mh,mw=mw,mh
            rows,cols=worker.slices(h,mh),worker.slices(w,mw)
            coverage=np.zeros((h,w),np.float32)
            for iy,(top,bottom,dy) in enumerate(rows):
                for ix,(left,right,dx) in enumerate(cols):
                    assert top%32==left%32==0
                    assert bottom-top<=mh and right-left<=mw
                    overlap=(dy,dx,rows[iy+1][2] if iy+1<len(rows) else 0,
                            cols[ix+1][2] if ix+1<len(cols) else 0)
                    worker.feather(coverage[top:bottom,left:right],overlap)
            assert coverage.min()>.99 and coverage.max()<1.01
    print("PASS  Landscape, portrait and square tile coverage",flush=True)


def integration(folder):
    src=folder/'check.mp4'
    ff('-f','lavfi','-i','testsrc2=s=320x180:r=24000/1001:d=0.20',
       '-f','lavfi','-i','sine=frequency=440:duration=0.20','-c:v','libx264',
       '-vf','setparams=range=limited:colorspace=smpte170m:color_primaries=bt709:color_trc=iec61966-2-1',
       '-colorspace','smpte170m','-color_trc','iec61966-2-1','-color_primaries','bt709','-c:a','aac',src)
    m=engine.inspect(src)
    assert (m.matrix,m.transfer,m.primaries)==("smpte170m","iec61966-2-1","bt709")
    large=replace(m,w=1280,h=720)
    assert engine.model_size(large,2160,engine.PLUS)==(5120,2880)
    assert engine.model_size(replace(m,w=720,h=1280),2160,engine.PLUS)==(2880,5120)
    assert engine.model_size(m,2160,engine.PLUS)==(3840,2160)
    assert engine.model_size(large,2160,engine.FINE)==(3840,2160)
    stop=threading.Event()
    audio=lambda p:ff('-i',p,'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','-')
    same=audio(src)
    for mix,preview in ((0,False),(85,False),(100,True)):
        p=engine.export(m,1080,mix,engine.REFINE,folder,preview)
        meta=engine.inspect(p)
        assert (meta.w,meta.h,meta.rate,meta.frames)==(1920,1080,m.rate,m.frames),meta
        assert (meta.matrix,meta.transfer,meta.primaries)==(m.matrix,m.transfer,m.primaries)
        if not preview:
            assert audio(p)==same
    pair=engine.pair(m,1080,engine.REFINE,.04,stop)
    image=np.frombuffer(pair,np.uint8).reshape(1080,3840,3)
    assert not np.array_equal(image[:,:1920],image[:,1920:])
    print("PASS  23.976 fps, zero mix, preview, audio, tags and export",flush=True)
    # Replace only the CUDA prediction with a deterministic intermediate. Test
    # the real conversion, oversampling, reduction, mixing and encoder paths.
    orig=engine.invoke
    observed=[]
    def fixture(cmd, *args, **kw):
        if len(cmd)>4 and str(cmd[4]).endswith("worker.py"):
            h,w=map(int,cmd[cmd.index('--dest')+1:cmd.index('--dest')+3])
            observed.append((w,h))
            count=1 if cmd[-1]!='-1' else m.frames
            with open(cmd[6],'xb') as out:
                for i in range(count):
                    out.write(bytes([168+i])*(h*w))
                    out.write(bytes([128])*(h*w//2))
            return b""
        return orig(cmd,*args,**kw)
    with patch.object(engine,'invoke',fixture):
        # Use a native 720p input so Plus can oversample both axes.
        full=folder/'720.mp4'
        ff('-i',src,'-vf','scale=1280:720','-c:v','libx264','-c:a','copy',full)
        large=engine.inspect(full)
        for model in [engine.FINE,engine.PLUS,engine.TEMPORAL]:
            p=engine.export(large,1080,100,model,folder)
            y=ff('-i',p,'-vf','extractplanes=y','-f','rawvideo','-')
            yy=np.frombuffer(y,np.uint8).reshape(-1,1080,1920)
            assert np.allclose(yy.mean(axis=(1,2)),168+np.arange(m.frames),atol=.5)
            assert audio(p)==same
        assert observed==[(1920,1080),(2560,1440),(1920,1080)],observed
    print("PASS  Three model pathways with simulated inference only",flush=True)
    p=engine.export(m,0,0,engine.REFINE,folder,fps='2x',method='ffmpeg')
    assert engine.inspect(p).frames==m.frames*2 and audio(p)==same
    stop.set()
    try:
        engine.export(m,1080,85,engine.REFINE,folder,cancel=stop)
    except engine.Cancelled:
        pass
    else:
        raise AssertionError("did not cancel")
    assert not list(folder.glob('.upscale-*'))
    print("PASS  Interpolation, cancel and scratch cleanup",flush=True)


if __name__=='__main__':
    filters()
    tiles()
    with tempfile.TemporaryDirectory() as tmp:
        integration(Path(tmp))
