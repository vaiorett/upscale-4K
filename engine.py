#!/usr/bin/env python3
"""upscale – offline super-resolution and frame interpolation. MIT."""
import motion
import argparse
import json
import os
import queue
import shutil
import subprocess as sp
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FORMATS = {".mp4", ".mov", ".mkv", ".m4v", ".webm"}
HEIGHTS = (1080, 1440, 2160)
TEMPORAL = "recavsr"
FINE = "fine"
PLUS = "fine-plus"
REFINE = "refine"
MODELS = (FINE, PLUS, REFINE, TEMPORAL)
LABELS = {FINE: "AI 精細重建", PLUS: "AI 超採樣", REFINE: "成片精修", TEMPORAL: "ReCaVSR 經典"}
TAG = {FINE: "ReCaVSR-Fine", PLUS: "ReCaVSR-Plus", REFINE: "Refine", TEMPORAL: "ReCaVSR"}


def model_size(m, height, model):
    """Oversample by at most 4/3 per dimension, and no higher than 4x source.
    Cap intermediate storage and avoid unnecessary enlargement for tiny inputs.
    """
    w, h = m.size(height)
    if model != PLUS or not height:
        return w, h
    scale = max(1., min(4/3, 4*m.w/w, 4*m.h/h, 6144/max(w, h)))
    return tuple(2 * round(v * scale / 2) for v in (w,h))


def encoding(model, active, motion=False):
    if active and model != TEMPORAL:
        return ["-crf", "12", "-preset", "medium", "-tune", "film"]
    return ["-crf", "14" if motion else "15", "-preset", "fast"]


RUNTIME = ROOT / "temporal"
LIMIT = 3.0
SHORT = 29


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Media:
    path: Path
    w: int
    h: int
    duration: float
    rate: Fraction
    audio: str
    frames: int
    stream: int
    matrix: str
    full: bool
    transfer: str = ""
    primaries: str = ""

    def size(self, height):
        if height == 0:
            return self.w,self.h
        if height not in HEIGHTS:
            raise ValueError("請選 1080、1440 或 2160。")
        k = height / min(self.w, self.h)
        w, h = (2 * round(x * k / 2) for x in (self.w, self.h))
        if max(w, h) > 8192:
            raise ValueError("影片比例過寬或過高，請改選較小的輸出尺寸。")
        return w, h


def collect(items):
    seen = set()
    for item in items:
        p = Path(item).expanduser().resolve()
        files = sorted(p.iterdir()) if p.is_dir() else [p]
        for f in files:
            if f.is_file() and f.suffix.lower() in FORMATS and f not in seen:
                if p.is_dir() and (f.name.startswith(".") or ".upscale-" in f.name):
                    continue
                seen.add(f)
                yield f


def inspect(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"找不到影片 {path.name}")
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise RuntimeError("找不到 ffmpeg 或 ffprobe，請安裝含 libx264 的 FFmpeg。")
    result = sp.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                     "-show_streams", "-show_format", "-of", "json", str(path)],
                    capture_output=True, text=True, timeout=25)
    if result.returncode:
        raise ValueError(result.stderr.strip()[-500:] or "這個檔案無法讀取。")
    data = json.loads(result.stdout)
    vids = [s for s in data["streams"] if s["codec_type"] == "video"
            and not s.get("disposition", {}).get("attached_pic")]
    if not vids:
        raise ValueError("這個檔案沒有影片畫面。")
    v = vids[0]
    w, h = v["width"], v["height"]
    for side in v.get("side_data_list", []):
        if abs(int(side.get("rotation", 0))) % 180 == 90:
            w, h = h, w
    if v.get("sample_aspect_ratio", "1:1") not in {"1:1", "0:1", "N/A"}:
        raise ValueError("目前只支援方形像素影片。請先轉為 1:1 像素比例。")
    if (v.get("color_transfer") in {"smpte2084", "arib-std-b67"} or
            "2020" in v.get("color_space", "") or v.get("color_primaries") in {"bt2020", "smpte432", "smpte431"}):
        raise ValueError("這是 HDR 或廣色域素材。本工具專為 SDR 影片設計，以免輸出偏色，已跳過。")
    rate = v.get("avg_frame_rate", "0/0")
    rate = Fraction(rate if rate not in {"0/0", "0/1"} else v.get("r_frame_rate", "24"))
    audio = next((s["codec_name"] for s in data["streams"] if s["codec_type"] == "audio"), "")
    matrix = v.get("color_space", "bt709")
    if matrix not in {"bt709", "smpte170m", "bt470bg"}:
        matrix = "bt709"
    return Media(path, w, h, float(v.get("duration") or data["format"].get("duration") or 0),
                 rate, audio, int(v.get("nb_frames", 0)), v["index"], matrix, v.get("color_range") == "pc",
                 v.get("color_transfer", ""), v.get("color_primaries", ""))


def graph(m, height, mix, model, mode):
    """The two branches always start on the same decoded frame and timebase."""
    if not 0 <= mix <= 100 or model not in MODELS or mode not in ("full", "preview", "pair"):
        raise ValueError("混合比例、模型或處理方式無效。")
    w, h = m.size(height)
    color = f"setparams=range=limited:colorspace={m.matrix}"
    if m.transfer and m.transfer != "unknown":
        color += f":color_trc={m.transfer}"
    if m.primaries and m.primaries != "unknown":
        color += f":color_primaries={m.primaries}"
    # Use a higher precision working format. Never sharpen the baseline.
    first = f"[0:{m.stream}]"
    if m.full:
        first += "scale=in_range=full:out_range=limited,"
    first += f"format=yuv420p,setparams=range=limited:colorspace={m.matrix},setsar=1"
    plain = (f"scale={w}:{h}:flags=bicubic:param0=0.333333:param1=0.333333,"
             "format=yuv420p10le,setsar=1")
    if mix:
        rate = f"{m.rate.numerator}/{m.rate.denominator}"
        prefix = f"{first},{plain},settb=expr=1/({rate}),setpts=N"
        prefix += "[base];" if mode == "full" else ",split[left][base];"
        alpha = 1 if mode == "pair" else mix / 100
        # Gray input is already in limited Y code values. Preserve the 8-bit
        # codes before widening, or swscale will compress the range twice.
        prefix += ("[1:v]scale=in_range=pc:out_range=pc,format=yuv420p,setparams=range=limited,"
                   f"format=yuv420p10le,settb=expr=1/({rate}),setpts=N,setsar=1,"
                   f"{color}[ai];"
                   f"[ai][base]blend=c0_opacity={alpha:.3f}:c1_opacity=0:c2_opacity=0:shortest=1")
        if mode == "full":
            return prefix + ",format=yuv420p[out]"
        prefix += "[mix];"
    else:
        prefix = f"{first},{plain}"
        if mode == "full":
            return prefix + ",format=yuv420p[out]"
        prefix += ",split[left][mix];"
    if mode == "pair":
        # hstack can drop the transfer and primaries even with encoder flags.
        return prefix + f"[left][mix]hstack,{color},scale=in_color_matrix={m.matrix}:in_range=tv:out_range=pc,format=rgb24[out]"
    half = (w // 4) * 2
    return (prefix + f"[left]crop={half}:{h}:0:0[l];[mix]crop={w-half}:{h}:{half}:0[r];"
            f"[l][r]hstack,drawbox=x={half-1}:y=0:w=2:h=ih:color=white@0.65:t=fill,"
            f"format=yuv420p,{color}[out]")


def luma_input(m, height, detail):
    w, h = m.size(height)
    return ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
            "-framerate", str(m.rate), "-i", str(detail)]


def command(m, height, mix, model, mode, seek=0, detail=None):
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror"]
    if mode == "pair" and seek > 0:
        args += ["-ss", f"{seek:.6f}"]
    args += ["-protocol_whitelist", "file", "-i", str(m.path)]
    if mix:
        if not detail:
            raise ValueError("缺少細節處理結果。")
        args += luma_input(m, height, detail)
    layout = "full" if mode == "short" else mode
    args += ["-filter_complex", graph(m, height, mix, model, layout), "-map", "[out]"]
    if mode == "pair":
        return args + ["-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    if mode == "preview":
        args += ["-t", str(LIMIT)]
    if mode == "short":
        args += ["-t", str(float(min(m.frames or SHORT, SHORT) / m.rate))]
    args += ["-map", "0:a:0?", "-c:v", "libx264", *encoding(model, mix),
             "-pix_fmt", "yuv420p", "-colorspace", m.matrix, "-color_range", "tv",
             "-movflags", "+faststart"]
    # On FFmpeg 7 blend can lose the last frame duration in passthrough
    # mode. Both branches already have consecutive PTS at the source rate.
    args += ["-r:v", str(m.rate), "-fps_mode", "cfr"] if mix else ["-fps_mode", "passthrough"]
    if m.transfer and m.transfer != "unknown":
        args += ["-color_trc", m.transfer]
    if m.primaries and m.primaries != "unknown":
        args += ["-color_primaries", m.primaries]
    if m.audio == "aac" and mode == "full":
        args += ["-c:a", "copy"]
    elif m.audio:
        args += ["-c:a", "aac", "-b:a", "192k"]
    return args + ["-progress", "pipe:1", "-nostats", "-y"]


def invoke(args, cancel, on_time=None, on_model=None, progress_rate=None):
    """Consume ffmpeg progress or a single raw frame, with cancellable I/O."""
    if cancel.is_set():
        raise Cancelled
    with tempfile.TemporaryFile() as log:
        child = sp.Popen(args, cwd=ROOT, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=log)
        events = queue.Queue()

        def reader():
            try:
                if on_model is not None:
                    for line in child.stdout:
                        if line.startswith(b"progress="):
                            events.put(line[9:].decode(errors="replace").strip())
                elif on_time is not None:
                    for line in child.stdout:
                        if progress_rate and line.startswith(b"frame="):
                            val = line.strip().split(b"=")[1].strip()
                            if val.isdigit():
                                events.put(int(val) / float(progress_rate))
                        elif not progress_rate and line.startswith(b"out_time_us="):
                            val = line.strip().split(b"=")[1]
                            if val.isdigit():
                                events.put(int(val) / 1e6)
                else:
                    events.put(child.stdout.read())
            finally:
                events.put(None)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        payload = b""
        try:
            while True:
                if cancel.is_set():
                    raise Cancelled
                try:
                    event = events.get(timeout=.1)
                except queue.Empty:
                    continue
                if event is None:
                    break
                if on_model is not None:
                    fraction, message = event.split(" ", 1)
                    on_model(float(fraction), message)
                elif on_time is None:
                    payload = event
                else:
                    on_time(event)
            code = child.wait(timeout=10)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except sp.TimeoutExpired:
                    child.kill()
                    child.wait()
            thread.join()
            child.stdout.close()
        log.seek(0)
        detail = log.read().decode(errors="replace").strip()
        if code or (detail and on_model is None):
            if on_model is not None:
                raise RuntimeError("運算失敗，已停止這支影片。\n" +
                                   (detail[-1200:] or f"結束碼 {code}"))
            raise RuntimeError(detail[-1200:] or f"FFmpeg 結束碼 {code}")
        return payload


class ModelBatch:
    """One serial ReCaVSR process per queue. Never keep it between exports."""
    def __init__(self):
        self.child = None

    def start(self, command):
        events = self.events = queue.Queue()
        self.log = tempfile.TemporaryFile()
        try:
            child = self.child = sp.Popen([*command, "--batch"], cwd=ROOT,
                stdin=sp.PIPE, stdout=sp.PIPE, stderr=self.log)
        except BaseException:
            self.log.close()
            raise

        def read():
            try:
                for line in child.stdout:
                    if line.startswith(b"progress=") or line.strip() == b"job_done":
                        events.put(line.strip())
            finally:
                events.put(None)
        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()

    def close(self, abort=False):
        child, self.child = self.child, None
        if child is None:
            return
        if abort and child.poll() is None:
            child.terminate()
        try:
            child.stdin.close()
        except BrokenPipeError:
            pass
        try:
            child.wait(timeout=3)
        except sp.TimeoutExpired:
            child.kill()
            child.wait()
        self.reader.join()
        child.stdout.close()
        self.log.close()

    def infer(self, command, job, cancel, notify):
        if cancel.is_set():
            raise Cancelled
        if self.child is None:
            self.start(command)
        try:
            self.child.stdin.write((json.dumps(job) + "\n").encode("ascii"))
            self.child.stdin.flush()
            while not cancel.is_set():
                try:
                    event = self.events.get(timeout=.1)
                except queue.Empty:
                    continue
                if event == b"job_done":
                    return
                if event is None:
                    self.log.seek(0)
                    detail = self.log.read().decode(errors="replace").strip()
                    raise RuntimeError("ReCaVSR 處理程序意外結束。\n" + detail[-1200:])
                fraction, message = event[9:].decode(errors="replace").split(" ", 1)
                notify(float(fraction), message)
            raise Cancelled
        except BaseException:
            # No partial job or unconsumed message can leak into the next clip.
            self.close(abort=True)
            raise


@contextmanager
def model_batch(paths, fps):
    # Release GPU memory before running a separate interpolation model.
    batch = ModelBatch() if len(paths) > 1 and not fps else None
    try:
        yield batch
    finally:
        if batch is not None:
            batch.close()


def check_runtime(neural=True):
    python = RUNTIME / ".venv/bin/python"
    if not python.is_file():
        raise RuntimeError("找不到運算環境。請執行安裝程式修復。")
    if not neural:
        return python
    from temporal.download import FILES
    for filename, (size, _) in FILES.items():
        path = RUNTIME / "checkpoints" / filename
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"ReCaVSR 權重不完整　{filename}。請完成模型安裝。")
    return python


def reconstruct(m, height, scratch, cancel, notify, *, seconds=None, sample=False,
                model=TEMPORAL, batch=None, short=False):
    if model == REFINE:
        return finish(m, height, scratch, cancel, notify, model, seconds, sample)
    w, h = model_size(m, height, model)
    python = check_runtime()
    if model != TEMPORAL:
        def status(f, text):
            notify(.78 * f, text)
    else:
        status = notify
    source, detail = Path(scratch)/"input.rgb", Path(scratch)/"output.y"
    # Preview uses the same causal prefix and padded blocks as export. Bound
    # the history for seeks in long clips to keep previews interactive.
    frame, start, count = -1, 0, 0
    if seconds is not None:
        frame = max(0, round(seconds * m.rate))
        if m.frames:
            frame = min(frame, m.frames - 1)
        start = max(0, (frame - 37) // 8 * 8)
        frame -= start
        count = 21 + max(0, (frame - 20 + 7)//8) * 8
    elif short:
        count = SHORT
    elif sample:
        count = round(LIMIT * m.rate)
    estimated = count or m.frames or round(m.duration * m.rate)
    if m.frames:
        estimated = min(estimated, m.frames - start)
    needed = estimated * m.w*m.h*3 + (1 if seconds is not None else estimated)*w*h
    if needed > shutil.disk_usage(scratch).free * .95:
        raise RuntimeError(f"暫存空間不足。這次推理約需 {needed/2**30:.1f} GiB。")
    status(0, f"準備 ReCaVSR 連續影格　{w} × {h}…")
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror",
            "-protocol_whitelist", "file", "-i", str(m.path), "-map", f"0:{m.stream}"]
    if count:
        args += ["-frames:v", str(count)]
    trim = f"trim=start_frame={start}," if start else ""
    scale = f"scale=in_color_matrix={m.matrix}:in_range={'pc' if m.full else 'tv'}:out_range=pc"
    args += ["-vf", trim+scale, "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
             "-f", "rawvideo", str(source)]
    invoke(args, cancel)
    n, rem = divmod(source.stat().st_size, m.w*m.h*3)
    if not n or rem or frame >= n:
        raise RuntimeError("無法取得完整來源影格。")
    expected = 1 if frame >= 0 else n
    # Check the actual decoded count too, even when container duration was missing.
    if expected*w*h > shutil.disk_usage(scratch).free * .95:
        raise RuntimeError("重建暫存空間不足。")
    cmd = [str(python), "-E", "-s", "-B", str(RUNTIME/"worker.py")]
    prefer = model == FINE and height == 2160 and (m.w, m.h) == (1280, 720)
    job = [str(source), str(detail),
           "--src", str(m.h), str(m.w), "--dest", str(h), str(w), "--matrix", m.matrix,
           "--luma-only", *(["--prefer-six"] if prefer else []), "--frame", str(frame)]
    if batch is None:
        invoke(cmd + job, cancel, on_model=status)
    else:
        batch.infer(cmd, job, cancel, status)
    if not detail.exists() or detail.stat().st_size != expected*w*h:
        raise RuntimeError("ReCaVSR 回傳影格不足。")
    source.unlink()
    number = (start + frame) if frame >= 0 else None
    if model == TEMPORAL:
        return detail, number
    return finish(m, height, scratch, cancel,
                  lambda f, msg: notify(.78 + .22*f, msg), model, seconds, sample,
                  detail, number)


def finish(m, height, scratch, cancel, notify, model, seconds, sample, raw=None, number=None):
    """The same pre-encode endpoint serves export, stills and interpolation."""
    python = check_runtime(neural=False)
    dw, dh = m.size(height)
    sw, sh = model_size(m, height, model)
    gray = raw is None
    if gray:
        # Keep the Y plane at video range. Don't round-trip through RGB.
        raw = Path(scratch)/"original.y"
        if seconds is not None:
            number = max(0, round(seconds*m.rate))
            if m.frames:
                number = min(m.frames-1, number)
        count = 1 if number is not None else (round(LIMIT*m.rate) if sample else 0)
        estimated = count or m.frames or round(m.duration * m.rate)
        needed = estimated * dw * dh
        if needed > shutil.disk_usage(scratch).free*.95:
            raise RuntimeError(f"暫存空間不足，精修約需 {needed/2**30:.1f} GiB。")
        notify(0., "正在讀取原片亮度…")
        args = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror",
                "-protocol_whitelist", "file", "-i", str(m.path), "-map", f"0:{m.stream}"]
        if count:
            args += ["-frames:v", str(count)]
        vf = f"trim=start_frame={number}," if number else ""
        if m.full or (m.w,m.h) != (dw,dh):
            vf += (f"scale={dw}:{dh}:flags=spline+accurate_rnd:"
                   f"in_range={'pc' if m.full else 'tv'}:out_range=tv,")
        vf += "format=yuv420p,extractplanes=y"
        invoke(args + ["-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", str(raw)], cancel)
    count, rem = divmod(raw.stat().st_size, sw*sh)
    if rem or not count:
        raise RuntimeError("無法取得完整亮度影格。")
    if raw.parent != Path(scratch) or raw == m.path:
        raise ValueError("只能在本次暫存目錄內精修。")
    # Already encoded material tends to be softer than a fresh AI prediction.
    cmd = [str(python), "-E", "-s", "-B", str(ROOT/"detail.py"), str(raw), "--compact-gray",
           "--src-size", str(sh), str(sw), "--dest", str(dh), str(dw),
           "--gain", "1.42" if gray else "0.94"]
    invoke(cmd, cancel, on_model=notify)
    if raw.stat().st_size != count*dw*dh:
        raise RuntimeError("精修影格數或尺寸不符。")
    return raw, number


def pair(m, height, model, seconds, cancel, on_model=lambda f, msg: None):
    if model is not None and model not in MODELS:
        raise ValueError("不支援此升頻模型。")
    w, h = m.size(height)
    if not height:
        filters = f"scale={w}:{h}:flags=bicubic,format=rgb24,split[a][b];[a][b]hstack"
        data = invoke(["ffmpeg","-nostdin","-v","error","-ss",str(seconds),
                       "-protocol_whitelist","file","-i",str(m.path),"-map",f"0:{m.stream}",
                       "-vf",filters,"-frames:v","1","-pix_fmt","rgb24","-f","rawvideo","pipe:1"],cancel)
    else:
        with tempfile.TemporaryDirectory(prefix=".upscale-preview-") as scratch:
            if model is None:
                number = max(0, round(seconds*m.rate))
                if m.frames:
                    number = min(number, m.frames-1)
                args = command(m, height, 0, REFINE, "pair")
            else:
                detail, number = reconstruct(m, height, scratch, cancel, on_model,
                                             seconds=seconds, model=model)
                args = command(m, height, 100, model, "pair", detail=detail)
            idx = args.index("-filter_complex") + 1
            args[idx] = args[idx].replace(f"[0:{m.stream}]", f"[0:{m.stream}]trim=start_frame={number},", 1)
            data = invoke(args, cancel)
    if len(data) != w * h * 6:
        raise RuntimeError("這個時間點沒有完整畫面，請往前調整預覽位置。")
    return data


def export(m, height=1080, mix=100, model=TEMPORAL, out_dir=None, preview=False,
           cancel=None, on_progress=lambda fraction: None, on_model=None, fps=None, method="rife",
           *, batch=None, short=False):
    cancel = cancel or threading.Event()
    mode = "preview" if preview else "full"
    if not 0 <= mix <= 100 or model not in MODELS:
        raise ValueError("混合比例或模型無效。")
    rate = motion.target(m,fps,method)
    if short:
        if rate or not mix or not height or model == REFINE:
            raise ValueError("29 幀全畫面試片需要 AI 升頻、非零混合比例與原幀率。")
        mode, preview = "short", True
    if not height:
        if not rate:
            raise ValueError("原尺寸模式請選擇補幀幀率。")
        mix=0
    enhanced = bool(mix)
    dest = Path(out_dir).expanduser().resolve() if out_dir else m.path.parent / "upscale"
    dest.mkdir(parents=True, exist_ok=True)
    length = min(m.duration, LIMIT) if preview else m.duration
    label = ("sample-" if rate else "AB-") if preview else ""
    if short:
        length = min(m.duration, float(SHORT / m.rate))
        label = "sample29-"
    name = f"{m.path.stem}.upscale-{label}" + (f"{height}p-{mix}pct" if height else "original")
    if mix:
        name += "-" + TAG[model]
    if rate:
        name += f"-{method}-{float(rate):g}fps"
    # Keep incomplete files hidden; never replace an existing export or source.
    with tempfile.TemporaryDirectory(prefix=".upscale-", dir=dest) as scratch:
        tmp = Path(scratch) / "render.mp4"
        detail = None
        start = (.60 if rate else .94) if enhanced else 0
        def report(f, message):
            if on_model:
                on_model(f,message)
            else:
                on_progress(f)
        if enhanced:
            detail, _ = reconstruct(m, height, scratch, cancel,
                lambda f,s:report(start*f,s), sample=preview, model=model,
                batch=batch if rate is None else None, short=short)
        if rate:
            motion.process(sys.modules[__name__],m,height,mix,model,detail,preview,rate,method,
                           scratch,tmp,cancel,lambda f,s:report(start+(1-start)*f,s))
        else:
            args = command(m, height, mix, model, mode, detail=detail)
            def encoded(t):
                fraction = min(.99, t/length) if length else 0
                report(start+(1-start)*fraction, f"編碼 {result_size}　{fraction:.0%}")
            result_size = " × ".join(map(str,m.size(height)))
            invoke(args + [str(tmp)], cancel, encoded, progress_rate=m.rate)
        result = inspect(tmp)
        if (result.w, result.h) != m.size(height) or bool(result.audio) != bool(m.audio):
            raise RuntimeError("驗證輸出尺寸或音軌時發現異常，未儲存。")
        if not rate and (abs(float(result.rate - m.rate)) > .001 or result.matrix != m.matrix or
                         (m.primaries and m.primaries != result.primaries) or
                         (m.transfer and m.transfer != result.transfer)):
            raise RuntimeError("輸出幀率或色彩標記與來源不同，未儲存。")
        if not preview and not rate and m.frames and result.frames != m.frames:
            raise RuntimeError("輸出影格數與來源不同，未儲存。")
        if short and m.frames and result.frames != min(m.frames, SHORT):
            raise RuntimeError("短試片影格數不符，未儲存。")
        if cancel.is_set():
            raise Cancelled
        for num in range(1, 100000):
            target = dest / (name + ("" if num == 1 else f"-{num}") + ".mp4")
            try:
                # O_EXCL reserves a unique name, including on non-POSIX filesystems.
                with target.open("xb"):
                    pass
            except FileExistsError:
                continue
            try:
                os.replace(tmp, target)
            except Exception:
                target.unlink(missing_ok=True)
                raise
            on_progress(1.0)
            return target
    raise RuntimeError("無法建立新的檔名，請改選輸出資料夾。")


def main():
    p = argparse.ArgumentParser(description="本機影片升頻與紋理精修")
    p.add_argument("inputs", nargs="+", help="影片或資料夾")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--height", type=int, choices=HEIGHTS+(0,), default=1080, help="短邊像素，0 保留原尺寸")
    p.add_argument("--fps",choices=["2x","48","50","60"])
    p.add_argument("--method",choices=motion.OPTIONS,default="rife")
    p.add_argument("--mix", type=int, default=100, help="處理後亮度比例，0–100")
    p.add_argument("--model", choices=MODELS, default=FINE, help="fine 精細重建，fine-plus 超採樣，refine 精修成片，recavsr 經典")
    p.add_argument("--preview", action="store_true", help="前三秒左右分屏")
    a = p.parse_args()
    paths = list(collect(a.inputs))
    if not paths:
        p.error("請指定存在的本機影片或資料夾。")
    failed = 0
    with model_batch(paths, a.fps) as batch:
        for path in paths:
            try:
                print(export(inspect(path), a.height, a.mix, a.model, a.out_dir, a.preview,
                             on_model=lambda f, msg: print(msg, flush=True),
                             fps=a.fps, method=a.method, batch=batch), flush=True)
            except Exception as exc:
                failed += 1
                print(f"{path.name} — {exc}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
