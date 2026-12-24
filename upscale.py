#!/usr/bin/env python3
"""upscale graphical front end for Linux. MIT."""
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QThread, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QIcon, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSlider,
    QStyleFactory, QVBoxLayout, QWidget
)

import engine
import motion
from compare import CompareView

ROOT = engine.ROOT
SIZES = (*engine.HEIGHTS,0)
FPS = (None,"2x",48,50,60)


def label(text, name=""):
    obj = QLabel(text)
    obj.setObjectName(name)
    obj.setTextFormat(Qt.TextFormat.PlainText)
    return obj


def button(text, handler, name=""):
    obj = QPushButton(text)
    obj.setObjectName(name)
    obj.setCursor(Qt.CursorShape.PointingHandCursor)
    obj.clicked.connect(handler)
    return obj


def row(*widgets, spacing=9):
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    for w in widgets:
        if w is None:
            lay.addStretch()
        else:
            lay.addWidget(w)
    return lay


def box(margin=16):
    pane = QFrame()
    pane.setObjectName("box")
    lay = QVBoxLayout(pane)
    lay.setContentsMargins(margin, margin, margin, margin)
    lay.setSpacing(10)
    return pane, lay


def rule():
    obj = QFrame()
    obj.setObjectName("rule")
    obj.setFixedHeight(1)
    return obj


def flexible(obj):
    obj.setMinimumWidth(0)
    obj.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return obj


def fit(obj, text):
    obj.setText(obj.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, max(70, obj.width()-3)))
    obj.setToolTip(text)


class BoardMeter:
    """Optional local sampler for the single GPU. Never interrupt an export."""
    def __init__(self):
        self.attempted = False
        self.proc = None
        self.peak = self.total_clock = self.nclock = 0
        self.index = None
        self.multiple = False

    def begin(self):
        if self.attempted:
            return
        self.attempted = True
        cmd = ["nvidia-smi", "--query-gpu=index,memory.used,clocks.sm",
               "--format=csv,noheader,nounits", "-lms", "200"]
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL", *cmd]
        if not shutil.which("nvidia-smi"):
            return
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, errors="replace")
        except OSError:
            return
        self.thread = threading.Thread(target=self.read, args=(self.proc.stdout,), daemon=True)
        try:
            self.thread.start()
        except RuntimeError:
            self.thread = None
            self.close()

    def read(self, stream):
        for line in stream:
            try:
                index, memory, clock = line.strip().split(",")
                index, memory = int(index), float(memory)
            except ValueError:
                continue
            if self.index is not None and index != self.index:
                self.multiple = True
                continue
            self.index = index
            self.peak = max(self.peak, memory / 1024)
            try:
                self.total_clock += float(clock)
                self.nclock += 1
            except ValueError:
                pass

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return ""
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if self.thread:
            self.thread.join()
        proc.stdout.close()
        if self.multiple or not self.peak:
            return ""
        text = f" · 整卡取樣峰值 {self.peak:.2f} GiB"
        if self.nclock:
            text += f" · 平均 SM {self.total_clock/self.nclock:.0f} MHz"
        return text


class Task(QThread):
    progress = Signal(int, str)

    def __init__(self, kind, files, height, mix, model, dest, seconds, fps, method):
        super().__init__()
        self.kind, self.files = kind, files
        self.height, self.mix, self.model = height, mix, model
        self.dest, self.seconds = dest, seconds
        self.fps,self.method=fps,method
        self.stop = threading.Event()
        self.errors, self.results = [], []
        self.rebuild_stats = ""
        self.images = self.media = None

    def run(self):
        with engine.model_batch(self.files, self.fps) as batch:
            self.run_queue(batch)

    def run_queue(self, batch):
        for idx, path in enumerate(self.files):
            if self.stop.is_set():
                return
            meter = BoardMeter()
            try:
                media = self.media = engine.inspect(path)
                def report(fraction, message):
                    if self.kind != "frame" and message.startswith("ReCaVSR 5B 已載入"):
                        meter.begin()
                    if self.kind != "frame" and message.startswith("重建 ") and "PyTorch 峰值" in message:
                        message += meter.close()
                        self.rebuild_stats = message
                        print(f"[{idx+1}/{len(self.files)}] {message}", flush=True)
                    self.progress.emit(round(1000 * (idx+fraction) / len(self.files)), message)
                if self.kind == "frame":
                    w, h = media.size(self.height)
                    if self.seconds is None:
                        self.seconds = max(0, min(media.duration / 2, 1.5))
                    data = engine.pair(media, self.height, self.model if self.mix else None, self.seconds, self.stop, report)
                    frame = QImage(data, 2*w, h, 6*w, QImage.Format.Format_RGB888)
                    self.images = (frame.copy(0, 0, w, h), frame.copy(w, 0, w, h))
                    return
                def update(f):
                    n = len(self.files)
                    self.progress.emit(round(1000*(idx + f)/n),
                                       f"{idx+1} / {n}　{f:.0%}　{path.name}")
                update(0)
                path_out = engine.export(media, self.height, self.mix, self.model, self.dest,
                                         self.kind == "sample", self.stop, update, report, self.fps,
                                         self.method, batch=batch, short=self.kind == "short")
                self.results.append(path_out)
            except engine.Cancelled:
                return
            except Exception as exc:
                self.errors.append(f"{path.name}\n{exc}")
            finally:
                meter.close()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.files = []
        self.dest = self.active = self.pending = self.result = self.media = None
        self.closing = False
        self.setWindowTitle("upscale  ·  4K 細節版  ·  3080 Laptop  ·  6 區塊優先")
        self.setWindowIcon(QIcon(str(ROOT / "mark.svg")))
        self.setMinimumSize(900, 680)
        self.resize(1140, 756)
        self.wrap = QWidget()
        self.wrap.setObjectName("wrap")
        self.setCentralWidget(self.wrap)
        layout = QVBoxLayout(self.wrap)
        layout.setContentsMargins(22, 16, 22, 14)
        layout.setSpacing(14)
        logo = QLabel()
        logo.setPixmap(self.windowIcon().pixmap(38, 38))
        self.add_button = button("＋  加入影片", self.pick)
        self.folder = button("加入資料夾", self.pick_folder)
        self.scale_mode = button("升頻（可補幀）", self.enable_scaling)
        self.fps_mode = button("只補幀", self.enable_interpolation_only)
        self.fps_mode.setToolTip("保留每支影片的原始解析度，跳過升頻預覽與處理。")
        self.modes = QButtonGroup(self)
        for mode in (self.scale_mode, self.fps_mode):
            mode.setCheckable(True)
            self.modes.addButton(mode)
        self.scale_mode.setChecked(True)
        self.last_size = 2
        self.last_scale_fps = None
        layout.addLayout(row(logo, label("upscale", "brand"), None, self.scale_mode,
                             self.fps_mode, None, self.folder, self.add_button))
        body = QHBoxLayout()
        body.setSpacing(15)
        layout.addLayout(body, 1)
        left, viewer = box(14)
        body.addWidget(left, 1)
        self.meta = flexible(label("支援橫向與直向影片", "info"))
        self.zoom = button("1:1 原尺寸", self.toggle_zoom, "tiny")
        self.zoom.setCheckable(True)
        self.zoom.setToolTip("放大到實際像素後，拖曳畫面可平移。")
        self.view_title = label("畫面比較", "title")
        viewbar = row(self.view_title, self.meta, self.zoom, spacing=14)
        viewbar.setStretch(1, 1)
        viewer.addLayout(viewbar)
        self.compare = CompareView()
        self.compare.zoom_changed.connect(self.zoom.setChecked)
        self.compare.setToolTip("雙擊想看的位置，以 1:1 查看。左右拖曳分隔線，按住空白鍵看原片。")
        self.compare.files_dropped.connect(self.add)
        self.compare.browse.connect(self.pick)
        viewer.addWidget(self.compare, 1)
        self.loading = label("正在計算細節預覽…", "info")
        self.loading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.loading.setStyleSheet("background:#0d1117; border-radius:9px;")
        self.loading.hide()
        viewer.addWidget(self.loading, 1)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.setToolTip("拖到想比較的時間點，放開即可預覽。")
        self.when = label("0.00 s", "info")
        self.seek.valueChanged.connect(self.seek_time)
        self.seek.sliderReleased.connect(self.refresh)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        viewer.addLayout(row(label("預覽位置", "small"), self.seek, self.when))
        viewer.addWidget(rule())
        self.count = label("影片佇列  ·  0")
        self.remove = button("移除選取", self.remove_file, "flat")
        self.clear_all = button("清空", self.reset, "flat")
        viewer.addLayout(row(self.count, None, self.remove, self.clear_all))
        self.listing = QListWidget()
        self.listing.setMinimumHeight(50)
        self.listing.setMaximumHeight(95)
        self.listing.currentRowChanged.connect(self.select)
        viewer.addWidget(self.listing)
        right, controls = box(19)
        controls.setSpacing(7)
        right.setFixedWidth(339)
        body.addWidget(right)
        self.scale_panel = QWidget()
        scale_controls = QVBoxLayout(self.scale_panel)
        scale_controls.setContentsMargins(0, 0, 0, 0)
        scale_controls.setSpacing(7)
        scale_controls.addWidget(label("輸出解析度", "title"))
        self.resolution = QComboBox()
        self.resolution.addItems(["1080p    Full HD", "1440p    QHD", "2160p    4K UHD", "原尺寸    只補幀"])
        self.resolution.setCurrentIndex(self.last_size)
        self.resolution.currentIndexChanged.connect(self.change_size)
        scale_controls.addWidget(self.resolution)
        self.model = QComboBox()
        for key, name in [(engine.FINE,"AI 精細重建  ·  ReCaVSR 5B"),
                          (engine.PLUS,"AI 超採樣  ·  ReCaVSR 5B  慢"),
                          (engine.REFINE,"成片精修  ·  CPU"),
                          (engine.TEMPORAL,"經典  ·  原版 ReCaVSR 5B")]:
            self.model.addItem(name, key)
        if not Path("/dev/nvidiactl").exists() or not (engine.RUNTIME/"checkpoints/transformer.safetensors").is_file():
            self.model.setCurrentIndex(self.model.findData(engine.REFINE))
        self.model.setToolTip("原片可選 AI 精細重建。超採樣會先在更高解析度運算。已經是 4K 的影片可選成片精修。")
        self.model.currentIndexChanged.connect(self.change_method)
        self.base_only = False
        scale_controls.addWidget(self.model)
        self.amount = label("100%", "percent")
        scale_controls.addLayout(row(label("細節混合比例"), None, self.amount))
        self.mix = QSlider(Qt.Orientation.Horizontal)
        self.mix.setRange(0, 100)
        self.mix.setValue(85)
        self.mix.valueChanged.connect(self.change_mix)
        scale_controls.addWidget(self.mix)
        self.presets = []
        for title, value in [("原質 0", 0), ("柔和 60", 60), ("自然 85", 85), ("全效 100", 100)]:
            b = button(title, lambda _, v=value: self.mix.setValue(v), "tiny")
            b.setCheckable(True)
            b.clicked.connect(lambda: self.change_mix(self.mix.value()))
            self.presets.append((b, value))
        scale_controls.addLayout(row(*(b for b, _ in self.presets), spacing=5))
        controls.addWidget(self.scale_panel)
        self.fps_title = label("只補幀  ·  保留原始解析度", "title")
        self.fps_title.hide()
        controls.addWidget(self.fps_title)
        self.hint = label("只混合明暗細節，保留原本的色彩。", "small")
        self.hint.setWordWrap(True)
        controls.addWidget(self.hint)
        controls.addWidget(rule())
        self.fps=QComboBox()
        self.fps.addItems(["原幀率","2 倍","48 fps","50 fps","60 fps"])
        self.method=QComboBox()
        self.method.addItems(["RIFE 4.26  ·  AI","FFmpeg  ·  CPU","SPEED  ·  AI 2×"])
        self.method.setToolTip("RIFE 可指定幀率。FFmpeg 使用 CPU 動態補償。SPEED 只支援兩倍幀率。")
        fields=QHBoxLayout()
        for caption,widget,weight in (("輸出幀率",self.fps,4),("補幀方式",self.method,6)):
            column=QVBoxLayout()
            column.setSpacing(4)
            column.addWidget(label(caption,"info"))
            column.addWidget(widget)
            fields.addLayout(column,weight)
        controls.addLayout(fields)
        self.motion_info=label("","small")
        controls.addWidget(self.motion_info)
        self.fps.currentIndexChanged.connect(self.ui_state)
        self.method.currentIndexChanged.connect(self.ui_state)
        controls.addStretch(1)
        controls.addWidget(rule())
        self.where = button("變更", self.destination, "flat")
        self.default_dir = button("還原", self.default, "flat")
        controls.addLayout(row(label("儲存位置"), None, self.default_dir, self.where))
        self.place = flexible(label("原片旁的 upscale 資料夾", "info"))
        controls.addWidget(self.place)
        self.trial = button("匯出 3 秒分屏試片", lambda: self.request("sample"))
        self.trial.setToolTip("只處理目前選取影片的開頭。左側一般放大，右側套用目前的細節比例。")
        self.render = button("匯出全部", lambda: self.request("export"), "action")
        self.short_trial = button("29 幀全畫面", lambda: self.request("short"))
        self.short_trial.setToolTip("選用原幀率，匯出目前影片開頭最多 29 幀，保留整幅升頻畫面。")
        controls.addLayout(row(self.trial, self.short_trial))
        controls.addWidget(self.render)
        self.status = flexible(label("", "info"))
        self.stop = button("取消處理", self.cancel, "tiny")
        self.open_result = button("播放成品", lambda: self.open(False), "tiny")
        self.open_dir = button("開啟資料夾", lambda: self.open(True), "tiny")
        self.details = button("查看原因", self.show_errors, "tiny")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        layout.addWidget(self.bar)
        bottom = row(self.status, self.details, self.open_result, self.open_dir, self.stop)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setStretch(0, 1)
        layout.addLayout(bottom)
        self.status.setMinimumHeight(30)
        self.stop.hide()
        self.details.hide()
        self.open_result.hide()
        self.open_dir.hide()
        self.errors = []
        self.change_mix(self.mix.value())
        self.ui_state()
        self.status.setText("選擇上方的「升頻（可補幀）」或「只補幀」，再加入影片。")
        self.shortcuts = [QShortcut(QKeySequence(k), self, activated=f)
                          for k, f in (("Ctrl+O", self.pick), ("Delete", self.remove_file))]
        self.controls = controls

    def resizeEvent(self, event):
        if hasattr(self, "controls"):
            self.controls.setSpacing(4 if self.height() < 725 else 7)
            self.scale_panel.layout().setSpacing(self.controls.spacing())
        super().resizeEvent(event)

    def busy(self):
        return any(job and job.kind != "frame" for job in (self.active, self.pending))

    def ui_state(self):
        free, has = not self.busy(), bool(self.files)
        scale=bool(SIZES[self.resolution.currentIndex()])
        fps=FPS[self.fps.currentIndex()]
        self.fps.model().item(0).setEnabled(scale)
        speed_ok = fps=="2x" or (bool(self.media) and fps==self.media.rate*2 and len(self.files)==1)
        if self.method.currentIndex()==2 and not speed_ok:
            self.method.setCurrentIndex(0)
        self.method.model().item(2).setEnabled(speed_ok)
        self.method.setEnabled(free and bool(fps))
        for control in (self.add_button,self.folder,self.listing,self.where,self.resolution,self.fps,
                        self.scale_mode, self.fps_mode):
            control.setEnabled(free)
        for control in (self.mix,self.model,*(b for b,_ in self.presets)):
            control.setEnabled(free and scale)
        self.trial.setText("匯出 3 秒動態試片" if fps else "3 秒分屏")
        self.short_trial.setVisible(scale and not fps and self.model.currentData()!=engine.REFINE)
        self.short_trial.setEnabled(free and has and self.mix.value()>0)
        if fps:
            self.trial.setToolTip("用目前的解析度和幀率輸出前三秒，保留完整畫面。")
            text = "選「2 倍」可用 SPEED。試片可看動作。" if not speed_ok else "播放動態試片確認移動邊緣。"
            if self.media:
                rate=self.media.rate
                target=rate*2 if fps=="2x" else fps
                text = f"{float(rate):g} → {float(target):g} fps　·　" + ("保持原速" if target>rate else "請選更高幀率")
            self.motion_info.setText(text)
        else:
            self.trial.setToolTip("左側一般放大，右側為升頻結果。")
            self.motion_info.setText("保留來源幀率，僅調整解析度。")
        for control in (self.remove, self.clear_all, self.trial, self.render):
            control.setEnabled(free and has)
        self.seek.setEnabled(free and has and self.media is not None and self.media.duration > .1)
        self.zoom.setEnabled(has and self.media is not None)
        self.default_dir.setVisible(self.dest is not None)
        self.default_dir.setEnabled(free)
        self.stop.setVisible(self.active is not None)
        self.stop.setEnabled(True)
        self.count.setText(f"影片佇列  ·  {len(self.files)}")
        self.render.setText(f"匯出全部  ·  {len(self.files)} 支" if has else "匯出全部")

    def pick(self):
        if not self.busy():
            selected, _ = QFileDialog.getOpenFileNames(self, "加入原始影片", "",
                                   "影片 (*.mp4 *.mov *.m4v *.mkv *.webm *.MP4 *.MOV *.MKV *.M4V *.WEBM)")
            if selected:
                self.add(selected)

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "加入資料夾內的影片")
        if d:
            self.add([d])

    def add(self, paths):
        if self.busy():
            return
        try:
            new = [p for p in engine.collect(paths) if p not in self.files]
        except OSError as exc:
            self.error([str(exc)])
            return
        if not new:
            self.status.setText("沒有可加入的新影片。支援 MP4、MOV、M4V、MKV 和 WebM。")
            return
        start = len(self.files)
        self.files.extend(new)
        self.listing.blockSignals(True)
        for index, f in enumerate(new, start):
            self.listing.addItem(f"{index+1:02d}     {f.name}")
            self.listing.item(index).setToolTip(str(f))
        self.listing.blockSignals(False)
        self.listing.setCurrentRow(start)
        self.ui_state()

    def remove_file(self):
        idx = self.listing.currentRow()
        if self.busy() or idx < 0:
            return
        if len(self.files) == 1:
            self.reset()
            return
        self.files.pop(idx)
        self.listing.blockSignals(True)
        self.listing.takeItem(idx)
        for n, path in enumerate(self.files):
            self.listing.item(n).setText(f"{n+1:02d}     {path.name}")
        self.listing.setCurrentRow(min(idx, len(self.files)-1))
        self.listing.blockSignals(False)
        self.select(self.listing.currentRow())

    def reset(self):
        if self.busy():
            return
        self.timer.stop()
        self.cancel()
        self.files.clear()
        self.listing.clear()
        self.compare.clear()
        self.media = None
        self.seek.setValue(0)
        self.meta.setText("支援橫向與直向影片")
        self.details.hide()
        self.bar.setValue(0)
        self.ui_state()
        self.status.setText("佇列已清空，原檔保留。")

    def select(self, index):
        if index >= 0 and not self.busy():
            self.compare.clear()
            self.media = None
            self.seek.setValue(0)
            self.refresh()

    def toggle_zoom(self):
        self.compare.set_zoom(self.zoom.isChecked())

    def enable_scaling(self):
        self.resolution.setCurrentIndex(self.last_size)

    def enable_interpolation_only(self):
        self.resolution.setCurrentIndex(SIZES.index(0))

    def change_size(self):
        index = self.resolution.currentIndex()
        scale = bool(SIZES[index])
        self.scale_mode.setChecked(scale)
        self.fps_mode.setChecked(not scale)
        self.scale_panel.setVisible(scale)
        self.fps_title.setVisible(not scale)
        self.view_title.setText("畫面比較" if scale else "原片預覽")
        if scale:
            self.last_size = index
            if self.last_scale_fps is not None:
                self.fps.model().item(0).setEnabled(True)
                self.fps.setCurrentIndex(self.last_scale_fps)
                self.last_scale_fps = None
        else:
            self.last_scale_fps = self.fps.currentIndex()
            if self.last_scale_fps == 0:
                self.fps.setCurrentIndex(1)
        if not self.files:
            self.status.setText("加入影片後選擇解析度與幀率。" if scale else
                                "加入影片後選擇幀率與補幀方式。每支影片都會保留原始解析度。")
        self.change_mix(self.mix.value())
        self.ui_state()
        self.refresh()

    def change_method(self):
        self.base_only = True
        self.change_mix(self.mix.value())
        self.ui_state()
        if self.mix.value():
            self.refresh()

    def change_mix(self, value):
        if hasattr(self,"short_trial"):
            self.short_trial.setEnabled(bool(value and self.files and not self.busy()))
        self.amount.setText(f"{value}%")
        for b, v in self.presets:
            b.setChecked(value == v)
        model = self.model.currentData()
        self.compare.effect_label = engine.LABELS[model]
        self.compare.set_mix(value)
        if not SIZES[self.resolution.currentIndex()]:
            self.hint.setText("保持原速，跳過升頻。選「2 倍」會將 24 fps 補至 48 fps，30 fps 補至 60 fps。")
        elif not value:
            self.hint.setText("0% 僅輸出一般放大。調高比例以檢視細節處理。")
        elif model == engine.REFINE:
            self.hint.setText("適合已有的 4K 成片。保護平滑區和逆光邊緣，雙擊畫面可檢查髮絲與眼睛。")
        elif model == engine.PLUS:
            self.hint.setText("720p 到 4K 先算 5120 × 2880 再縮回。較慢，建議先試片檢查細髮與眼睛。")
        elif model == engine.FINE:
            self.hint.setText("從原片重建多幀細節，保留來源色彩。雙擊眼睛或髮絲可用 1:1 對照。")
        else:
            self.hint.setText("沿用原本的多幀重建與編碼設定，保留來源色彩。")
        if value and self.base_only and SIZES[self.resolution.currentIndex()] and not self.busy():
            self.base_only = False
            self.timer.start(160)

    def destination(self):
        path = QFileDialog.getExistingDirectory(self, "選擇輸出資料夾")
        if path:
            self.dest = Path(path)
            self.ui_state()
            fit(self.place, path)

    def default(self):
        self.dest = None
        self.place.setText("原片旁的 upscale 資料夾")
        self.place.setToolTip("")
        self.ui_state()

    def seconds(self):
        if not self.media:
            return 0
        end = max(0, self.media.duration - max(.08, 1.5 / (float(self.media.rate) or 24)))
        return self.seek.value() / 1000 * end

    def seek_time(self):
        self.when.setText(f"{self.seconds():.2f} s")
        if self.media and not self.seek.isSliderDown() and not self.busy():
            self.timer.start(350)

    def refresh(self):
        if self.files and not self.busy() and self.listing.currentRow() >= 0:
            self.request("frame")

    def request(self, kind):
        if self.busy() or not self.files:
            return
        self.timer.stop()
        job = Task(kind, self.files.copy() if kind == "export" else [self.files[self.listing.currentRow()]],
                   SIZES[self.resolution.currentIndex()], self.mix.value(),
                   self.model.currentData(), self.dest,
                   self.seconds() if self.media else None,FPS[self.fps.currentIndex()],
                   motion.OPTIONS[self.method.currentIndex()])
        self.details.hide()
        if self.active:
            self.pending = job
            self.active.stop.set()
            self.ui_state()
        else:
            self.start(job)

    def start(self, job):
        self.active = job
        self.bar.setRange(0, 0)
        if job.kind == "frame":
            self.base_only = not bool(job.mix)
            self.compare.setVisible(False)
            self.loading.setText(f"{engine.LABELS[job.model]}　正在產生預覽…" if job.height and job.mix else "讀取原片…")
            self.loading.show()
            self.meta.setText("正在產生預覽…")
            self.status.setText("正在計算升頻預覽…" if job.height else "正在讀取原片…")
        else:
            self.status.setText("準備匯出…")
            self.open_result.hide()
            self.open_dir.hide()
        self.ui_state()
        job.progress.connect(self.progress)
        job.finished.connect(self.done)
        job.start()

    def progress(self, value, message):
        if not self.active or self.active.stop.is_set():
            return
        self.bar.setRange(0, 1000)
        self.bar.setValue(value)
        fit(self.status, message)
        if self.active.kind == "frame":
            self.loading.setText(self.loading.fontMetrics().elidedText(
                message, Qt.TextElideMode.ElideRight, max(250, self.loading.width()-24)))

    def cancel(self):
        self.pending = None
        if self.active:
            self.active.stop.set()
            self.stop.setEnabled(False)
            self.status.setText("取消中…")

    def done(self):
        job = self.active
        self.active = None
        job.deleteLater()
        self.loading.hide()
        self.compare.show()
        if self.closing:
            self.close()
            return
        if self.pending:
            new, self.pending = self.pending, None
            self.start(new)
            return
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        if job.kind == "frame":
            self.media = job.media
            self.meta.setText("尚無預覽")
            if job.images:
                self.compare.single = not job.height
                self.compare.base_label = "原片" if job.media.size(job.height) == (job.media.w,job.media.h) else "一般放大"
                self.compare.set_images(*job.images)
                m = job.media
                end = m.duration - max(.08, 1.5 / (float(m.rate) or 24))
                self.seek.blockSignals(True)
                self.seek.setValue(round(1000*job.seconds/end) if end > 0 else 0)
                self.seek.blockSignals(False)
                self.when.setText(f"{round(job.seconds * m.rate)/float(m.rate):.2f} s")
                w, h = m.size(job.height)
                fit(self.meta, f"{m.w} × {m.h}   →   {w} × {h}     ·     {float(m.rate):.2f} fps")
                if not job.height:
                    fit(self.meta, f"{m.w} × {m.h}     ·     {float(m.rate):g} fps")
                    self.status.setText("目前顯示原片。按「匯出 3 秒動態試片」檢查補幀效果。")
                else:
                    kind = engine.LABELS[job.model] if job.mix else "一般放大"
                    self.status.setText(f"{kind}　·　雙擊局部查看實際像素，按住空白鍵對照。")
        else:
            if job.results:
                self.result = job.results[-1]
                self.open_result.show()
                self.open_dir.show()
                self.open_result.setText("播放試片" if job.kind in ("short","sample") else "播放成品")
                self.open_dir.setToolTip(str(self.result.parent))
                self.open_result.setToolTip(str(self.result))
                self.bar.setValue(1000)
                if job.kind == "short":
                    fit(self.status, "全畫面試片已儲存　" + job.rebuild_stats)
                elif job.kind == "sample":
                    self.status.setText("補幀試片已儲存。按「播放試片」查看動作。" if job.fps else "試片已儲存。左側為一般放大，右側為細節處理結果。")
                else:
                    info = job.rebuild_stats if len(job.results)==1 and job.rebuild_stats else self.result.parent
                    fit(self.status, f"完成 {len(job.results)} 支　·　{info}")
        if job.stop.is_set():
            if job.kind == "frame":
                self.compare.clear()
            self.status.setText(f"已取消。已完成的 {len(job.results)} 支影片會保留。")
        elif job.errors:
            if job.kind == "frame":
                self.compare.clear()
            self.error(job.errors)
        self.ui_state()

    def error(self, errors):
        self.errors = errors
        self.details.show()
        if "CUDA" in errors[0] or "顯存" in errors[0]:
            self.status.setText("顯卡或顯存不可用。可選「成片精修」和「原幀率」用 CPU 處理。")
        else:
            self.status.setText(f"有 {len(errors)} 項處理失敗。請查看原因。")

    def show_errors(self):
        box = QMessageBox(self)
        box.setWindowTitle("處理資訊")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(self.errors[0][:270])
        box.setDetailedText("\n\n".join(self.errors))
        box.exec()

    def open(self, folder):
        path = self.result.parent if folder else self.result
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.error([f"無法開啟 {path}"])

    def closeEvent(self, event):
        self.timer.stop()
        if self.active:
            self.closing = True
            self.cancel()
            event.ignore()
        else:
            event.accept()


def make_app():
    app = QApplication(sys.argv[:1])
    app.setApplicationName("upscale")
    app.setDesktopFileName("upscale-4k")
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setFont(QFont("Noto Sans CJK TC", 10))
    sheet = (ROOT / "style.qss").read_text(encoding="utf-8")
    app.setStyleSheet(sheet.replace("_CHEVRON_", '"' + str(ROOT / "down.svg") + '"'))
    return app


if __name__ == "__main__":
    app = make_app()
    window = Window()
    window.show()
    if sys.argv[1:]:
        QTimer.singleShot(0, lambda: window.add(sys.argv[1:]))
    sys.exit(app.exec())

