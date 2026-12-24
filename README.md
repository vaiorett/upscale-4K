# upscale 4K 細節版

本機離線影片升頻、紋理精修與 AI 補幀工具（支援 1080p / 1440p / 2160p 4K，保留原始音軌）。所有影格與模型推理均在本機完成。

> **模型權重未包含在 Git 儲存庫中**，請依下方「安裝與官方模型下載」從官方連結下載並校驗 SHA-256。

---

## 安裝與官方模型下載

### 系統需求
- Linux x86-64，系統 Python 3.10+ 與 `PySide6`
- 含 `libx264` 的 `ffmpeg` / `ffprobe`，以及 `curl`、[uv](https://docs.astral.sh/uv/)
- AI 升頻（ReCaVSR）與 AI 補幀（RIFE / SPEED）需支援 BF16 的 NVIDIA CUDA 顯卡（建議顯存 16 GB 以上）；僅使用「成片精修」與 FFmpeg 補幀可在 CPU 上運作。

### 方式一：一鍵建立環境並從官方來源下載全部模型（推薦）

```sh
git clone https://github.com/vaiorett/upscale-4K.git
cd upscale-4K
sh setup-temporal.sh
python3 -B upscale.py
```

若已建好環境，只需單獨下載或校驗模型，可直接執行：

```sh
# 下載全部官方權重（支援斷點續傳與 SHA-256 校驗，並自動將 SPEED 轉為 safetensors）
temporal/.venv/bin/python -B download_models.py

# 只下載特定模型（recavsr / rife / speed）
temporal/.venv/bin/python -B download_models.py --only recavsr
temporal/.venv/bin/python -B download_models.py --only rife
temporal/.venv/bin/python -B download_models.py --only speed

# 僅檢查本機權重是否完整
temporal/.venv/bin/python -B download_models.py --verify
```

### 方式二：手動從官方連結下載模型

請從下列官方連結下載權重，並放置到對應路徑（`temporal/checkpoints/*.json` 設定檔已隨程式碼提供，請勿刪除）：

| 模型 | 授權 | 大小 | 官方下載連結 | 本機存放路徑 | SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| **ReCaVSR 5B** Transformer | Apache-2.0 | 9.88 GiB | [kopper/ReCaVSR — transformer.safetensors](https://huggingface.co/kopper/ReCaVSR/resolve/9c874580eedeea516f31ee1f7c562a311dbf9cf7/transformer.safetensors) | `temporal/checkpoints/transformer.safetensors` | `a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae` |
| **ReCaVSR 5B** FlashDecoder | Apache-2.0 | 218 MiB | [kopper/ReCaVSR — flashdecoder.safetensors](https://huggingface.co/kopper/ReCaVSR/resolve/9c874580eedeea516f31ee1f7c562a311dbf9cf7/flashdecoder.safetensors) | `temporal/checkpoints/flashdecoder.safetensors` | `f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8` |
| **ReCaVSR 5B** Prompt Embedding | Apache-2.0 | 4.0 MiB | [kopper/ReCaVSR — prompt.safetensors](https://huggingface.co/kopper/ReCaVSR/resolve/9c874580eedeea516f31ee1f7c562a311dbf9cf7/prompt.safetensors) | `temporal/checkpoints/prompt.safetensors` | `325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5` |
| **Practical-RIFE 4.26** | MIT | 21.6 MiB | [Comfy-Org/Frame-Interpolation — rife_v4.26.safetensors](https://huggingface.co/Comfy-Org/Frame-Interpolation/resolve/aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc/frame_interpolation/rife_v4.26.safetensors) | `models/rife.safetensors` | `151874592c877740e5db11522f4514df569eeafb0a0fcb2696f16e9e8d317c94` |
| **SPEED**（2× 擴散補幀） | Apache-2.0 | 447 MiB | [bbldCVer-hf/SPEED — speed.pt](https://huggingface.co/bbldCVer-hf/SPEED/resolve/06525dc071b4f18e822cf55d25ed6bfa858d4544/speed.pt) | 下載為 `models/speed.pt` 後執行 `download_models.py --only speed` 轉為 `models/speed.safetensors` | `abd078f6a1135a84e13f0003e996d121d4adc2c41adf5f67d933c76c958243cd`（`speed.pt`） |

上游官方儲存庫參考：
- ReCaVSR：[github.com/kopperx/ReCaVSR](https://github.com/kopperx/ReCaVSR) · [huggingface.co/kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR)
- Practical-RIFE 4.26：[github.com/hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) · [huggingface.co/Comfy-Org/Frame-Interpolation](https://huggingface.co/Comfy-Org/Frame-Interpolation)
- SPEED：[github.com/bbldCVer/SPEED](https://github.com/bbldCVer/SPEED) · [huggingface.co/bbldCVer-hf/SPEED](https://huggingface.co/bbldCVer-hf/SPEED)

---

## 第一次使用

先選模式，再拖入影片。選 **2160p** 和 **原幀率**，用滑桿選擇細節混合比例。雙擊畫面中的髮絲、眼睛或衣服以 1:1 檢查，拖動分隔線對照。按住空白鍵看處理前，鬆開回到比較。再次雙擊恢復整幅畫面。

| 來源 | 模式 | 起始比例 | 作用 |
| --- | --- | --- | --- |
| 720p 或 1080p 的人物原片 | AI 精細重建 | 85% | 以 ReCaVSR 5B 重建後，分別調整細紋和局部明暗。 |
| 髮絲、睫毛仍然偏軟的特寫 | AI 超採樣 | 85–100% | 先以更高解析度重建，再濾波縮至輸出尺寸。16:9 的 720p 到 4K 會先算 5120 × 2880，顯存不足時會改用小區塊。 |
| 已完成的 4K 影片 | 成片精修 | 85–100% | 用 CPU 增強現有紋理，降低平滑區、逆光輪廓與單像素噪點的增益。只要精修已有的 48 fps 成片，請選原幀率。 |
| 要和先前的結果比較 | 經典 | 原有比例 | 使用原版 ReCaVSR 重建和編碼參數。 |

0% 只做一般縮放。其他比例代表處理後亮度所佔的權重。色度來自原片。看到皮膚過硬、頭髮閃動或光暈時先降到 60%。對於臉只佔幾十個像素、失焦或拖影強的畫面，模型可能猜錯五官或增加不存在的細節。

---

## 匯出與核對

- 用「匯出 3 秒分屏試片」看動態。開啟補幀時試片會改成全畫面。先確認原幀率的效果，再依需要補幀。RIFE、SPEED 需要 CUDA。FFmpeg 補幀使用 CPU。
- 「匯出全部」預設存入輸入影片旁的 `upscale` 子目錄。同名結果會另加序號。新模式用 H.264、CRF 12、medium 和 film 調校，完整匯出時保留第一條 AAC 音軌，其他音訊轉 AAC。字幕與額外音軌不會保留。只支援固定幀率、方形像素的 SDR 影片。
- AI 超採樣的中間尺寸每個方向最多為目標的 4/3，放大時以來源 4 倍為上限。若目標已達來源 4 倍，直接在目標尺寸重建。超採樣較耗時，不保證每個鏡頭都優於一般精細重建。
- 程式會在輸出位置暫存未壓縮影格。4K、48 fps 的 CPU 精修約需每秒影片 0.93 GiB 的暫存空間，建議先按鏡頭處理。結束或取消後會清理暫存。

命令列用法範例：

```sh
python3 -B engine.py "/path/to/input.mp4" --model fine --height 2160 --mix 85 --preview
python3 -B engine.py "/path/to/folder" --model fine-plus --height 2160 --mix 90 --out-dir "/path/to/output"
```

---

## 本機測試與授權

- 執行 `temporal/.venv/bin/python -B check_detail.py` 可檢查濾波、分區對齊、預覽、輸出、音訊、取消及補幀。測試中的 GPU 推理使用已知亮度的測試資料代替。
- 要驗證顯卡運算，請選「AI 精細重建」或「AI 超採樣」，加入一支短片並匯出試片。
- 原版說明和舊測試紀錄請見 [Original.md](Original.md)。模型和程式的授權見各目錄的 [LICENSE](LICENSE)、[NOTICE.md](NOTICE.md)、[temporal/LICENSE](temporal/LICENSE) 與 [speed_vfi/LICENSE](speed_vfi/LICENSE)。
