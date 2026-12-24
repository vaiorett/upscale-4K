# upscale

在 KDE 應用程式選單搜尋 **upscale**。所有影片都在本機處理。舊版捷徑已移出選單目錄，原本的兩個啟動檔仍在上層資料夾。新版會使用 `../FlowBlend/temporal` 裡的 Python、ReCaVSR 權重和運算環境，請保留該資料夾。

## 使用方式

1. 在視窗頂部選「只補幀」，再加入影片或資料夾。預覽和匯出會跳過升頻，保留每支影片的原始解析度與播放速度。預設使用 RIFE 兩倍補幀，選好幀率與補幀方式後按「匯出全部」。
2. 需要調整解析度時，在頂部選「升頻（可補幀）」，再選 1080p、1440p 或 2160p。直式影片依短邊計算。升頻使用 ReCaVSR 5B 多幀重建。將升頻細節比例設為 0% 時，匯出採用一般插值放大。
3. 「原幀率」保留原來的時間軸。「2 倍」會依每支影片的幀率分別計算，例如 24 變 48、25 變 50。也可以指定 48、50 或 60 fps。目標必須高於來源。混合幀率的佇列建議選「2 倍」。
4. 補幀預選 RIFE 4.26。想比較兩倍補幀可以改用 SPEED。無可用 CUDA 顯卡時可用 FFmpeg 搭配原尺寸或一般插值放大。模型載入失敗時會報錯。
5. 左邊為靜態預覽。開啟補幀時「匯出 3 秒動態試片」輸出開頭三秒的完整畫面。關閉補幀時試片以左右分屏比較升頻。動作請透過成片或動態試片判斷。
6. 「匯出全部」按順序處理佇列。預設寫入原片旁的 upscale 子資料夾。重複檔名自動編號，原檔會保留。也可以選擇其他儲存位置。

## 技術與限制

- 先算升頻，釋放升頻模型後再補幀，只做一次 H.264 成品編碼。升頻可保留原色度。原尺寸模式會跳過升頻模型。完整匯出複製第一條 AAC 音軌，其他音訊及試片轉 AAC。字幕和其他音軌未包含。
- 適用於固定幀率、方形像素的 SDR 影片。補幀需偶數寬高。時長以來源幀數及幀率推算並取最接近的整數幀。片尾沒有下一幀時沿用最後畫面。可變幀率、損壞或標記錯誤的檔案可能無法驗證。
- 本機 AI 補幀會暫存未壓縮的 4:2:0 畫面。1080p 24 → 48 fps 每秒影片約需 224 MB，4K 約需四倍，另加升頻及成片空間。取消會清理該次暫存。切鏡、遮擋、快速動作與極細線條仍可能產生重影。AI 補幀對大幅變化或近似靜止的幀對使用較近的來源幀。
- [FFmpeg minterpolate](https://ffmpeg.org/ffmpeg-filters.html#minterpolate) 使用 CPU。設定為雙向運動估計、EPZS 搜尋、自適應重疊區塊運動補償和可變區塊大小，保留預設切鏡偵測。
- [Practical-RIFE 4.26](https://github.com/hzwer/Practical-RIFE) 使用時間參數預測中間光流，支援指定時間位置。推理碼來自 [LocalSR](https://github.com/HerRei/local-upscale/tree/ade64f71b76ff488844f4f5c7939ea6e9a6952e6/src/localsr/video_models/rife)，詳見 [MIT 聲明](NOTICE.md)。權重採 [Comfy-Org 4.26](https://huggingface.co/Comfy-Org/Frame-Interpolation/tree/aa7009be4d1471ea0bac91d6fe4d7e4b637cbbfc/frame_interpolation) 的 safetensors，已比對 SHA-256。
- [SPEED](https://github.com/bbldCVer/SPEED/tree/5add4bee2afb3bfb9f8ca04424fa6d0ec8f18a28) 使用單步像素擴散模型預測正中間的畫面。此實作採用官方預設架構、PyTorch SDPA 和 BF16，僅支援兩倍幀率。程式和[官方模型](https://huggingface.co/bbldCVer-hf/SPEED) 採 [Apache 2.0](speed_vfi/LICENSE)。執行時只讀取已轉換並檢查過的 safetensors。
- 升頻模型及其授權詳見[原版說明](../FlowBlend/README.md)。本機圖形介面由系統 Python 和 PySide6 執行，AI 補幀使用既有 NVIDIA CUDA 環境。

## 這次實測

用 Flow-ReCaVSR-1080p.mp4（1920 × 1080、24 fps、72 幀）分別輸出 3 秒、48 fps、144 幀、H.264 CRF 14 的影片。三版的 AAC 資料雜湊均與原片相同。獨立單次匯出計時涵蓋載入、補幀、編碼和檔案驗證，未包含之前升頻的時間。

| 方法 | 匯出時間 | 模型分配顯存峰值 | 補回 35 幀的平均亮度 PSNR |
| --- | ---: | ---: | ---: |
| FFmpeg | 48.4 秒 | CPU，未量測顯存 | 27.58 dB |
| RIFE 4.26 | 10.1 秒 | 0.53 GiB | 33.46 dB |
| SPEED | 22.5 秒 | 1.20 GiB | 33.07 dB |

畫質測試另用無損方式取原片偶數幀，12 → 24 fps 重建，再和原片第 1、3 至 69 幀（從 0 開始）逐一比對，排除沒有後幀的片尾。這衡量的是接近原片的程度。24 → 48 fps 沒有真實中間幀可供直接計分。顯存資料是 PyTorch 的分配峰值，未包含 CUDA 環境、桌面或升頻的用量。以上僅適用於本機 RTX 3080 Laptop 和這段素材。
