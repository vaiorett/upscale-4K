"""Offline diagnostic suite. Run with temporal/.venv/bin/python -B check_detail.py."""
from pathlib import Path
import json
import sys
import tempfile
import threading
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import MagicMock, patch
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
import cv2
import numpy as np
import engine
from detail import refine
from temporal import worker

# Match the worker's import path when it is launched as a script.
sys.path.insert(0, str(engine.RUNTIME))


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


def tile_policy(folder):
    """Exercise the CUDA allocation retry without a GPU or downloaded weights."""
    import torch
    gpu = "NVIDIA GeForce RTX 3080 Laptop GPU"
    src, out = folder / "input.rgb", folder / "output.y"
    args = worker.parse_job([str(src), str(out), "--src", "720", "1280",
                             "--dest", "2160", "3840", "--matrix", "bt709",
                             "--luma-only", "--prefer-six"])
    six, twelve, smaller = worker.SIZES[:3]
    for (h, w), n in [(six, 6), (twelve, 12)]:
        assert len(worker.slices(2160, h)) * len(worker.slices(3840, w)) == n
    assert worker.plans(args, 14.4, gpu, False)[:2] == [(six, False), (twelve, False)]
    assert worker.plans(args, 14.39, gpu, False)[0] == (twelve, False)
    assert worker.plans(args, 12.8, gpu, False)[0] == (smaller, False)
    assert worker.plans(args, 14.7, "Other GPU", False)[0] == (twelve, False)
    for override in [dict(prefer_six=False), dict(src=(1280, 720)), dict(dest=(1080, 1920))]:
        other = SimpleNamespace(**(vars(args) | override))
        assert worker.plans(other, 14.7, gpu, False)[0] == (twelve, False)
        assert worker.plans(other, 14.75, gpu, False)[0] == (six, False)

    src.write_bytes(bytes(720 * 1280 * 3))
    cuda = MagicMock()
    cuda.OutOfMemoryError = torch.cuda.OutOfMemoryError
    cuda.get_device_name.return_value = gpu
    cuda.mem_get_info.return_value = (5 * 2**30, 16 * 2**30)
    cuda.memory_reserved.return_value = 10 * 2**30
    cuda.max_memory_allocated.return_value = 13 * 2**30
    runtime = SimpleNamespace(cuda=cuda, inference_mode=torch.inference_mode)
    attempts = []

    def predict(models, frames, output, job, size, device):
        attempts.append((size, job.chunk_lq))
        if size == six:
            raise torch.cuda.OutOfMemoryError("simulated")
        output[:] = 128

    with (
        patch.object(worker, "torch", runtime, create=True),
        patch.object(worker, "np", np, create=True),
        patch.object(worker, "_six_failed", False),
        patch.object(worker, "run", predict),
        patch.object(worker, "status") as report,
    ):
        worker.run_job((), None, args)
        assert "12 區塊" in report.call_args.args[1] and "重試 1 次" in report.call_args.args[1]
        worker.run_job((), None, args)
        assert attempts == [(six, False), (twelve, False), (twelve, False)]
        assert "重試" not in report.call_args.args[1]
    print("PASS  Six-tile selection, simulated CUDA OOM and batch fallback", flush=True)


def resize_and_projection():
    import torch
    from recavsr_infer.models.lq_proj import LQ4xProj
    worker.cv2 = cv2
    cv2.setNumThreads(4)
    source = np.random.default_rng(6222).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    for height, width in [(2160, 3840), (2880, 5120), (1440, 2560), (1080, 1920)]:
        for interp in (cv2.INTER_LINEAR, cv2.INTER_CUBIC):
            full = cv2.resize(source, (width, height), interpolation=interp)
            for top, bottom, _ in worker.slices(height, 1184):
                for left, right, _ in worker.slices(width, 1920):
                    tile = worker.resize_tile(source, (top, bottom, left, right),
                                              (height, width), interp)
                    assert np.array_equal(tile, full[top:bottom, left:right])
    print("PASS  720p input and guide tiles match full-frame resize", flush=True)
    torch.manual_seed(22)
    torch.set_num_threads(1)
    with torch.inference_mode():
        layer = LQ4xProj(in_dim=1, out_dim=8, hidden_dim1=6, hidden_dim2=7)
        layer.out_proj.weight.normal_()
        a, b = layer.create_streaming_state(), layer.create_streaming_state()
        for length in (21, 8, 8, 8):
            x = torch.randn(1, 1, length, 32, 64)
            full = layer.forward_streaming(x, a)
            split = layer.project_in_chunks(x, b)
            torch.testing.assert_close(full, split, atol=1e-5, rtol=1e-5)
    print("PASS  Streaming projection across prefix and three body blocks on CPU", flush=True)


def tile_state():
    """Exercise real streaming code with small random weights and two tiles."""
    import torch
    from recavsr_infer.weights import make_model
    from recavsr_infer.models.flashdecoder.flashdecoder_wan22 import FlashDecoder
    worker.torch, worker.np, worker.cv2 = torch, np, cv2
    torch.manual_seed(552)
    config = json.loads((worker.WEIGHTS / "model_config.json").read_text())
    config.update(num_attention_heads=2, attention_head_dim=32, text_dim=32,
                  freq_dim=16, ffn_dim=96, num_layers=2,
                  lq_proj_hidden_dim1=16, lq_proj_hidden_dim2=24)
    config["static_kv_router"]["layer_actions"] = ["recent_2", "recent_4_anchor"]
    with torch.inference_mode(), patch.object(worker, "status"):
        model = make_model(config).eval()
        model.sr_proj.weight.normal_(std=.05)
        model.lq_proj.out_proj.weight.normal_(std=.05)
        vae = FlashDecoder(dim=64, depth=1, num_heads=1,
                           num_kv_groups=1, refinement_depth=1).eval()
        vae.decoder_type = "flashdecoder"
        vae.vae_config = json.loads((worker.WEIGHTS / "vae_config.json").read_text())
        models = model, vae, torch.randn((1, 8, 32))
        frames = np.random.default_rng(326).integers(0, 256, (26, 22, 76, 3), dtype=np.uint8)
        def run(src, n=-1):
            args = SimpleNamespace(frame=n, dest=(66, 228), matrix="bt709", chunk_lq=False)
            out = np.zeros((len(src) if n < 0 else 1, *args.dest), dtype=np.uint8)
            worker.run(models, src, out, args, (192, 192), torch.device("cpu"))
            return out
        full = run(frames)
        assert not np.array_equal(full[0], run(frames[::-1], 0)[0])
        for index in (0, 7, 20, 21, 25):
            assert np.array_equal(full[index], run(frames, index)[0])
    print("PASS  Independent clip state and frame previews across a block boundary", flush=True)


def batch_protocol(folder):
    # Exercise the real parent and worker protocol without loading CUDA weights.
    script = folder / "standin.py"
    script.write_text("""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from temporal import worker
def load():
    with Path(__file__).with_suffix('.log').open('a') as log:
        print(os.getpid(), file=log)
    return (), None
def run(models, device, args):
    if args.src[0] == 1:
        raise ValueError("fixture_error")
    if args.src[0] == 2:
        worker.status(.2, "waiting")
        time.sleep(10)
    args.output.write_text(str(args.source))
    worker.status(1, "ok")
worker.load_runtime, worker.run_job = load, run
worker.main()
""", encoding="utf-8")
    command = [sys.executable, "-E", "-s", "-B", str(script)]
    stop = threading.Event()
    outputs = [folder/"測試 1.y", folder/"test2.y"]
    def job(out, h=10):
        return [out.stem, str(out), "--src", str(h), "10", "--dest", "20", "20",
                "--matrix", "bt709", "--luma-only"]
    def status(f, msg):
        if msg == "waiting":
            stop.set()
    with engine.model_batch(outputs, None) as batch:
        for out in outputs:
            batch.infer(command, job(out), stop, status)
            assert out.read_text() == out.stem
        assert len(script.with_suffix(".log").read_text().splitlines()) == 1
        try:
            batch.infer(command, job(out, 1), stop, status)
        except RuntimeError as error:
            assert "fixture_error" in str(error) and batch.child is None
        else:
            raise AssertionError("worker error was lost")
        try:
            batch.infer(command, job(out, 2), stop, status)
        except engine.Cancelled:
            assert batch.child is None
        else:
            raise AssertionError("worker was not cancelled")
        stop.clear()
        batch.infer(command, job(out), stop, status)
        child = batch.child
    assert child.returncode == 0
    for files, fps in [(outputs, "2x"), (outputs[:1], None)]:
        with engine.model_batch(files, fps) as batch:
            assert batch is None
    print("PASS  Batch reuse, worker error, cancel, restart and exit", flush=True)


def integration(folder):
    src=folder/'check.mp4'
    ff('-f','lavfi','-i','testsrc2=s=320x180:r=24000/1001:d=0.20',
       '-f','lavfi','-i','anullsrc=r=44100:cl=stereo:d=0.20','-c:v','libx264',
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
            assert "--luma-only" in cmd
            h,w=map(int,cmd[cmd.index('--dest')+1:cmd.index('--dest')+3])
            observed.append((w,h))
            sh,sw=map(int,cmd[cmd.index('--src')+1:cmd.index('--src')+3])
            count=1 if cmd[-1]!='-1' else Path(cmd[5]).stat().st_size//(sh*sw*3)
            with open(cmd[6],'xb') as out:
                for i in range(count):
                    out.write(bytes([168+i])*(h*w))
            return b""
        return orig(cmd,*args,**kw)
    with patch.object(engine,'invoke',fixture), patch.object(engine, 'check_runtime', return_value=Path(sys.executable)):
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
        p = engine.export(large, 1080, 100, engine.FINE, folder, short=True)
        assert engine.inspect(p).frames == large.frames < 29
        longer = folder / 'longer.mp4'
        ff('-f','lavfi','-i','color=black:s=320x180:r=24:d=1.5','-c:v','libx264',longer)
        p = engine.export(engine.inspect(longer), 1080, 100, engine.FINE, folder, short=True)
        assert engine.inspect(p).frames == 29
        y = ff('-i',p,'-vf','extractplanes=y','-frames:v','1','-f','rawvideo','-')
        assert np.allclose(np.frombuffer(y, np.uint8).reshape(1080, 1920).mean(axis=0), 168, atol=1)
        print("PASS  Full-picture AI sample, 29-frame cap and shorter sources", flush=True)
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
    resize_and_projection()
    tile_state()
    with tempfile.TemporaryDirectory() as tmp:
        tile_policy(Path(tmp))
        batch_protocol(Path(tmp))
        integration(Path(tmp))
