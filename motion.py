"""Common timing, encoding and validation for interpolation with or without scaling."""
from fractions import Fraction
from pathlib import Path
import shutil

OPTIONS = ("rife", "ffmpeg", "speed")
LABEL = {"rife": "RIFE 4.26", "speed": "SPEED", "ffmpeg": "FFmpeg"}
MCI = "mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=epzs:vsbmc=1"


def target(m, fps, method):
    if not fps:
        return None
    if method not in OPTIONS:
        raise ValueError("請選擇補幀方式。")
    rate = m.rate*2 if fps == "2x" else Fraction(fps)
    if rate <= m.rate:
        raise ValueError(f"來源已有 {float(m.rate):g} fps。請選更高的幀率或保留原幀率。")
    if method == "speed" and rate != m.rate*2:
        raise ValueError("SPEED 只支援兩倍幀率。其他倍率請選 RIFE 或 FFmpeg。")
    if min(m.w, m.h)<32 or min(m.rate, m.duration)<=0 or m.duration*m.rate<3:
        raise ValueError("影片過短或無法確認幀率。")
    return rate


def process(engine, m, height, mix, model, detail, preview, rate, method, work, dest, stop, report):
    w, h = m.size(height)
    if w%2 or h%2:
        raise ValueError("補幀需要偶數寬、高。")
    length = min(m.duration,engine.LIMIT) if preview else m.duration
    src_count = m.frames or round(m.duration*m.rate)
    if preview:
        src_count = min(src_count,round(engine.LIMIT*m.rate))
    count = round(src_count*rate/m.rate)
    name = LABEL[method]
    report(0, f"準備 {name} 補幀　{float(m.rate):g} → {float(rate):g} fps")
    args = ["ffmpeg","-nostdin","-v","error","-xerror","-protocol_whitelist","file","-i",str(m.path)]
    if detail:
        args += engine.luma_input(m, height, detail)
    if height:
        graph = engine.graph(m,height,mix,model,"full").removesuffix("[out]")
    else:
        graph = f"[0:{m.stream}]" + ("scale=in_range=full:out_range=limited," if m.full else "") + "format=yuv420p"
    graph += f",trim=end_frame={src_count},setpts=PTS-STARTPTS"
    video = ["-map","[out]"]
    if method == "ffmpeg":
        graph += f",tpad=stop_mode=clone:stop=3,minterpolate=fps={rate}:{MCI},trim=end_frame={count}[out]"
        args += ["-filter_complex",graph]+video
    else:
        python = engine.RUNTIME/".venv/bin/python"
        if not python.exists() or not (engine.ROOT/"models"/(method+".safetensors")).is_file():
            raise RuntimeError(f"找不到 {name} 權重或執行環境。")
        raw, result = Path(work)/"src.yuv", Path(work)/"vfi.yuv"
        need = (src_count+count)*w*h*3//2
        if need>shutil.disk_usage(work).free*.93:
            raise RuntimeError(f"補幀暫存空間不足，需要約 {need/2**30:.1f} GiB。")
        engine.invoke(args+["-filter_complex",graph+"[out]"]+video+
                      ["-fps_mode","passthrough","-pix_fmt","yuv420p","-f","rawvideo",str(raw)],stop)
        if raw.stat().st_size!=src_count*w*h*3//2:
            raise ValueError("影格數和片長不一致，請先轉成固定幀率。")
        if detail:
            detail.unlink()
        cmd = [str(python),"-E","-s","-B",str(engine.ROOT/"interpolate.py"),method,
               str(raw),str(result),str(w),str(h),str(m.rate),str(rate),str(count),m.matrix]
        engine.invoke(cmd,stop,on_model=lambda f,s:report(.05+.86*f,s))
        if result.stat().st_size!=count*w*h*3//2:
            raise RuntimeError("AI 補幀結果長度錯誤。")
        raw.unlink()
        args = args[:args.index("-i")+2]
        args += ["-f","rawvideo","-pix_fmt","yuv420p","-s",f"{w}x{h}","-framerate",str(rate),"-i",str(result),"-map","1:v"]
        tags=f"setparams=range=limited:colorspace={m.matrix}"
        if m.primaries:
            tags+=f":color_primaries={m.primaries}"
        if m.transfer:
            tags+=f":color_trc={m.transfer}"
        args += ["-vf",tags]
    args += ["-map","0:a:0?", "-c:v","libx264",*engine.encoding(model, mix, motion=True),
             "-pix_fmt","yuv420p","-colorspace",m.matrix,"-color_range","tv",
             "-movflags","+faststart","-fps_mode","passthrough"]
    if m.primaries:
        args += ["-color_primaries",m.primaries]
    if m.transfer:
        args += ["-color_trc",m.transfer]
    if preview:
        args += ["-t",str(engine.LIMIT)]
    if m.audio:
        args += ["-c:a","copy"] if m.audio=="aac" and not preview else ["-c:a","aac","-b:a","192k"]
    last = .91 if method!="ffmpeg" else 0
    def progress(t):
        nonlocal last
        fraction = min(.99,t/length)
        last = max(last,.91+.09*fraction if method!="ffmpeg" else fraction)
        report(last, f"{name}　補幀與編碼　{float(rate):g} fps")
    engine.invoke(args+["-progress","pipe:1","-nostats","-n",str(dest)], stop, progress, progress_rate=rate)
    info = engine.inspect(dest)
    if info.rate!=rate or info.frames!=count or abs(info.duration-length)>1/float(rate)+.001:
        raise RuntimeError("幀率、幀數或片長驗證失敗，未儲存。")
    if (m.transfer and m.transfer!=info.transfer) or (m.primaries and m.primaries!=info.primaries):
        raise RuntimeError("影片色彩標記與來源不同，未儲存。")

