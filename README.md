# upscale 4K 細節版

本機離線影片升頻、紋理精修與 AI 補幀工具（支援 1080p / 1440p / 2160p 4K，保留原始音軌）。所有影格與模型推理均在本機完成。

> **模型權重未包含在 Git 儲存庫中**，請依下方「安裝與官方模型下載」從官方連結下載並校驗 SHA-256。

## 16 GB 顯卡與短片批次處理

以 1280 × 720 的真人風格素材為例，先選「AI 精細重建」、2160p、原幀率，保留介面預設的 85% 混合比例。按「29 幀全畫面」檢查轉頭時的眼睛、髮際線與衣服細紋。若出現閃動或皮膚過硬，先試 60–75%。只對需要更多細節的特寫試用「AI 超採樣」。

- RTX 3080 Laptop 在「AI 精細重建」將 1280 × 720 放大至 3840 × 2160 時，若可用顯存估計值達 14.4 GiB，優先使用 6 個重疊區塊。估計值包含 CUDA 空閒顯存及本程序的 PyTorch 保留顯存。若 6 區塊重建時顯存不足，會改用 12 區塊重試，同一批次的後續影片也會略過 6 區塊。其他顯卡與解析度沿用原有選擇方式。
- 原幀率批次匯出時，同一佇列共用一次載入的 ReCaVSR 5B 權重。每支影片和每個區塊都重新建立時序狀態。停止、結束佇列或推理失敗後會關閉處理程序。開啟補幀時仍逐支釋放模型，保留顯存給補幀程序。
- 整數倍放大時只縮放當前區塊需要的來源範圍。若顯存仍不足，程式可分段處理輸入投影或縮小區塊。區塊大小會影響重疊處的細節，建議先用試片檢查接縫。
- 若已安裝原版，可直接在原目錄套用補丁並重新啟動程式。原有模型、虛擬環境與素材可繼續使用。從完整原始碼壓縮檔安裝時，請先進入解壓後的目錄，從下方的 `sh setup-temporal.sh` 開始。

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

- 「29 幀全畫面」會匯出所選影片開頭最多 29 幀，需使用 AI 升頻、原幀率與大於 0% 的混合比例。「3 秒分屏」可左右對照一般放大與升頻結果。開啟補幀時改為 3 秒全畫面動態試片。RIFE、SPEED 需要 CUDA。FFmpeg 補幀使用 CPU。
- 終端機會列出每支影片的重建區塊數、耗時、fps 與 PyTorch 張量顯存峰值。耗時包含重試，不含載入權重、後續精修與編碼。單張 NVIDIA 顯卡且可執行 `nvidia-smi` 時，另以 200 毫秒間隔取樣整卡顯存用量與 SM 時脈。整卡取樣峰值包含其他程序，可能漏掉瞬間尖峰。
- 「匯出全部」預設存入輸入影片旁的 `upscale` 子目錄。同名結果會另加序號。新模式用 H.264、CRF 12、medium 和 film 調校，完整匯出時保留第一條 AAC 音軌，其他音訊轉 AAC。字幕與額外音軌不會保留。只支援固定幀率、方形像素的 SDR 影片。
- AI 超採樣的中間尺寸每個方向最多為目標的 4/3，放大時以來源 4 倍為上限。若目標已達來源 4 倍，直接在目標尺寸重建。超採樣較耗時，不保證每個鏡頭都優於一般精細重建。
- 暫存檔位於輸出目錄，結束或取消後會清理。重建結果只暫存亮度，精修時直接更新該暫存檔，來源影片保持不變。以 8 秒、24 fps 的 720p 影片用「AI 精細重建」升至 4K，輸入 RGB 與輸出亮度合計約 1.98 GiB。4K、48 fps 的 CPU 精修每秒約需 0.37 GiB。成品、補幀與超採樣的額外空間另計。

命令列用法範例：

```sh
python3 -B engine.py "/path/to/input.mp4" --model fine --height 2160 --mix 85 --preview
python3 -B engine.py "/path/to/folder" --model fine-plus --height 2160 --mix 90 --out-dir "/path/to/output"
```

---

## 本機測試與授權

- 執行 `temporal/.venv/bin/python -B check_detail.py` 可檢查濾波、區塊對齊、分段投影、批次復原、預覽、輸出、音訊、取消及補幀。測試使用小型 CPU 模型與已知亮度的測試資料，無需下載權重。
- 要驗證顯卡運算，請選「AI 精細重建」或「AI 超採樣」，加入一支短片並匯出試片。
- 原版說明和舊測試紀錄請見 [Original.md](Original.md)。模型和程式的授權見各目錄的 [LICENSE](LICENSE)、[NOTICE.md](NOTICE.md)、[temporal/LICENSE](temporal/LICENSE) 與 [speed_vfi/LICENSE](speed_vfi/LICENSE)。

---

## 作為 Agent Skill 使用（Claude Code / Cursor / Codex / Agensi）

本專案內建符合開放 `SKILL.md` 標準的 Agent Skill（位於 `skills/upscale-4k/`），提供三層自動路由（本機 NVIDIA GPU 離線重建 / 跨平台本機 CPU 精修與補幀 / 可選雲端英雄幀增強）及 1:1 畫質裁切驗收腳本：

```sh
# 1. 執行環境與素材預檢（唯讀，純標準庫）
python3 -B skills/upscale-4k/scripts/preflight.py "/path/to/input.mp4" --height 2160

# 2. 打包並安全自檢可上傳至 Agensi.io 等市集的 Skill 壓縮檔（不含模型權重）
python3 -B scripts/package_skill.py
```

打包後的檔案輸出至 `dist/upscale-4k-skill.zip`，可直接用於支援開放 `SKILL.md` 標準的 Agent 平台或市集。
