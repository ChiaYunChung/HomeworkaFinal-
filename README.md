# 互動式產品設計助理 (Interactive Product Design Assistant)

簡介
---
本專案為課程用的最小可行後端原型（MVP），示範如何結合 LLM（含 RAG 檢索與 prompt engineering）與 Diffusion 影像管線（ControlNet + LoRA 思想）來實作一個從手繪草圖到產品視覺樣式的互動式設計助理。

系統架構簡介
---
- 前端 (未包含在此 repo)：負責上傳草圖、提示詞編輯、顯示變體與迭代控制。
- 後端：使用 `FastAPI` 提供 REST API，管理上傳、任務提交與狀態查詢。
- 非同步背景任務（真實 Worker）：在 `main.py` 中以 `asyncio` 實作背景 Worker 行為；支援真實 LLM 調用與 Diffusion 推論；在實際系統中會以 Celery / Redis 或類似隊列將任務派發到 GPU Worker。
- LLM 優化：使用 OpenRouter API 調用 GPT-3.5-Turbo（或其他 LLM），將用戶簡短提示詞擴寫為符合 Stable Diffusion 1.5 的專業工業設計 prompt（fallback 時使用本地規則）。
- Diffusion Pipeline：Worker 使用 `diffusers` 庫載入 Stable Diffusion 1.5 + ControlNet（Canny edge detection），根據上傳草圖與 LLM 最佳化提示詞生成產品視覺化圖片，並套用 GPU 記憶體最佳化策略。
- 圖片儲存：生成的圖片存入本地 `./outputs` 資料夾，並在 job 結果中記錄檔案路徑。

高階流程
---
1. 前端請求後端取得上傳（presign URL）。
2. 使用 presign 上傳草圖至物件存儲 (S3 或 mock)。
3. 前端送出生成任務 (`POST /api/v1/jobs/submit`)。
4. 後端建立 job 並將任務入隊（在本地為 `asyncio` 模擬 worker）。
5. Worker 模擬執行 RAG → LLM prompt 優化 → Diffusion 影像生成，並在 `JOB_STORE` 中逐步更新 `progress`、`logs` 與 `results`。
6. 前端定期或透過 WebSocket 取得 job 狀態與結果。

本地端執行（快速開始）
---
以下步驟假設你在 Linux 或 macOS 環境，並且已安裝 Python 3.10+。

### 環境準備

1. 取得或進入專案資料夾：

```bash
cd /path/to/your/clone/HomeworkaFinal
```

2. 建立虛擬環境並啟用：

```bash
python -m venv .venv
source .venv/bin/activate
```

3. 安裝相依套件（包含 PyTorch GPU 版本、diffusers、transformers 等）：

```bash
pip install -r requirements.txt
```

4. （可選）設定 OpenRouter API：

為了使用 LLM 優化提示詞，需要設定 OpenRouter API key：

```bash
export OPENROUTER_API_KEY="your_openrouter_api_key_here"
```

若未設定，系統會自動使用本地簡單規則擴寫 prompt。

5. 驗證 GPU 可用性（推薦 NVIDIA RTX 2080 Ti 或同等級）：

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

### 啟動方式一：使用 Gradio 網頁介面 + 真實 LLM+Diffusion

這是**推薦的方式**，提供完整的 UI 體驗與真實 AI 推論。

6. 在第一個終端啟動 FastAPI 後端伺服器：

```bash
python main.py
```

伺服器預設在 `http://0.0.0.0:8000`。

啟動時會輸出：
```
🚀 使用 Device: cuda
📁 輸出目錄: ./outputs
🎮 GPU 顯存: 11.00 GB
```

7. 在第二個終端啟動 Gradio 前端應用：

```bash
python app.py
```

Gradio 應用會在 `http://localhost:7860` 啟動。

8. 在瀏覽器打開 `http://localhost:7860`，上傳草圖、輸入設計概念、調整生成參數，然後點擊「🚀 開始生成」按鈕。
   - 前端會自動呼叫後端的 presign + submit 端點。
   - 後端啟動背景 Worker，開始執行：
     1. 📝 LLM 優化 prompt（調用 OpenRouter 若有設定）
     2. 📐 準備控制影像（Canny edge detection）
     3. 🎨 Diffusion 生成（Stable Diffusion 1.5 + ControlNet）
     4. 💾 儲存結果至 `./outputs`
   - Gradio 自動輪詢 job 狀態，即時顯示進度條、日誌與生成結果。

### 啟動方式二：使用自動化測試腳本

如果只想驗證後端 API 流程，可以使用測試腳本。

6. 啟動 FastAPI 後端伺服器：

```bash
python main.py
```

7. 在另一個終端執行自動化測試腳本驗證流程：

```bash
python test_pipeline.py
```

該測試會自動：
- 呼叫 `POST /api/v1/uploads/presign` 取得 `asset_id`。
- 呼叫 `POST /api/v1/jobs/submit` 提交任務。
- 每 2 秒輪詢 `GET /api/v1/jobs/{job_id}`，並在終端印出 `progress`、新增 `logs`，直到 job 完成，最後列出 `results`。
- 生成的圖片會保存在 `./outputs/` 資料夾中。

檔案說明
---
- `main.py`：FastAPI 應用與真實背景 Worker（使用 asyncio）。包含 LLM 調用（OpenRouter）、ControlNet Diffusion 推論（fp16 最佳化）。
- `app.py`：Gradio 前端應用，提供網頁 UI（圖片上傳、提示詞編輯、進度顯示、結果展示）。
- `requirements.txt`：專案相依套件清單。
- `test_pipeline.py`：自動化測試腳本，用以驗證 presign → submit → poll 的整體流程。

GPU 顯存最佳化 (RTX 2080 Ti 11GB)
---
為了在 RTX 2080 Ti (11GB VRAM) 上運行而不出現 OOM，已實施以下優化：

1. **FP16 精度**：模型載入時使用 `torch.float16` 而非 float32，減半顯存。
2. **Attention Slicing**：啟用 `enable_attention_slicing()`，進一步降低峰值激活記憶體。
3. **DDIM Scheduler**：使用 DDIM 而非預設 Euler 排程器，加速推論（20 steps）。
4. **解析度限制**：預設解析度設為 512×512（可降低至 384×384 若有必要）。
5. **GPU 記憶體清理**：每個變體生成後明確刪除模型並呼叫 `torch.cuda.empty_cache()`。
6. **ControlNet 權重為 0.5**：降低 ControlNet 的影響權重以減輕計算。

推薦設置：
- 推論步數：20（平衡質量與速度）
- 解析度：512×512
- 批量大小：1（每次一個變體）
- Guidance scale：7.5（預設）

若仍然遇到 OOM，可進一步嘗試：
- 將解析度降至 384×384
- 使用 `enable_xformers_memory_efficient_attention()` 代替 `enable_attention_slicing()`
- 啟用 VAE 平鋪模式（未在此 repo 實施）

後續建議
---
- 整合 LoRA 微調支援以快速適配品牌風格（`peft` / `bitsandbytes`）。
- 實作真實的 RAG 檢索（FAISS + 向量化設計參考）。
- 將 Worker 遷移至 Celery + Redis，支援多 GPU 分散式推論。
- 加入 DreamBooth 或 Textual Inversion 以實現低樣本風格化。
- 部署至 Docker / Kubernetes 並支援 GPU 節點自動擴展。
- 加入認證、使用者配額、上傳內容過濾等資安機制。

License
---
此 repo 為教學示範用途，請依課程或機構規範選擇適合的授權方式。
