# Agent 協作紀錄（Workflow Log）

## 1. 開發工具組合

本專題在開發過程中，採用以下工具與技術組合：

- `VS Code Copilot Chat`
  - 用於題目發想、系統拆解、API 設計、前後端串接與除錯協作。
- `FastAPI`
  - 作為後端主框架，提供 RESTful API 與非同步 Job 管線。
- `Gradio`
  - 作為前端 Web UI 封裝層，負責圖片上傳、提示詞輸入、進度條、Logs 與結果預覽。
- `Stable Diffusion 1.5 + ControlNet Canny`
  - 作為本地端影像生成核心，將草圖轉成產品概念視覺化圖像。
- `OpenRouter`
  - 作為 LLM 介接入口，串接 `opencode / big-pickle` 類型模型，用於 prompt 優化與文字生成。
- `Python 生態系`
  - 包含 `httpx`, `Pydantic`, `torch`, `diffusers`, `opencv-python`, `Pillow` 等套件。

---

## 2. 開發歷程與引導 Prompt 紀錄

### 階段一：題目發想與方向收斂

**目標**
- 從「結合 LLM 與 Diffusion Model」的大方向，收斂成一個可落地、具實用性的生成式 AI 專題。

**引導 Prompt 紀錄**
> 「我正在修一門深度生成模型課程，需要設計一個結合 LLM（如 RAG、Prompt Engineering）與 Diffusion Model（如 ControlNet, LoRA）的生成式 AI 專題。請幫我發想 3 個具有實用性與創新性的專題提案，並說明各自的核心功能與技術堆疊。」

**Agent 回應重點**
- 提出 3 個專題方向。
- 比較每個題目的可行性與技術需求。
- 協助鎖定「互動式產品設計助理」作為最適合的實作主題。

---

### 階段二：拆解 11 項待辦清單與 RESTful API 規格定義

**目標**
- 將專題從構想轉成可執行的工程計畫。
- 規劃系統架構、資料流與 API 格式。

**引導 Prompt 紀錄**
> 「我決定選擇互動式產品設計助理這個題目。幫我拆解為具體的實作任務，定義系統架構、前後端介接方式與 API 資料交換格式。」

**Agent 回應重點**
- 建立 11 項待辦清單，涵蓋：
  - MVP 定義
  - 系統架構
  - 資料模型
  - RESTful API
  - RAG 整合
  - Diffusion pipeline
  - 非同步任務
  - 前端介接
  - 測試驗證
  - 部署與 CI
  - Demo 與文件
- 定義初步 API：
  - `POST /api/v1/uploads/presign`
  - `POST /api/v1/jobs/submit`
  - `GET /api/v1/jobs/{job_id}`
  - `POST /api/v1/prompt/iterate`
- 設計非同步任務流程與 Job 狀態輪詢機制。

---

### 階段三：FastAPI 骨架、非同步 Job 輪詢、GPU 顯存優化與前後端分離

**目標**
- 建立後端主體，讓流程能真正跑起來。
- 在 RTX 2080 Ti 11GB 的硬體限制下避免 OOM。

**引導 Prompt 紀錄**
> 「請幫我建立後端的核心結構，產出 `requirements.txt` 與 `main.py`。`main.py` 必須包含 presign、submit、job 查詢與 prompt iterate 路由，並先用 mock data 回傳。」

**Agent 回應重點**
- 建立 `FastAPI` skeleton。
- 使用 `Pydantic` 定義 request / response schema。
- 實作 Job Store 與 Asset Store 的暫存資料結構。
- 建立 background worker 的雛形，支援 Job 輪詢。
- 將任務流程切成：
  1. LLM prompt 優化
  2. ControlNet 控制影像處理
  3. Diffusion 圖像生成
  4. 本地儲存結果

**顯存優化引導**
> 「我的本地顯卡為 NVIDIA RTX 2080 Ti (11GB VRAM)。請幫我將背景任務更新為真實的模型推論程式碼，並採取顯存優化策略，例如 `enable_attention_slicing()`。」

**Agent 回應重點**
- 對 Diffusion pipeline 採用：
  - `torch.float16`
  - `enable_attention_slicing()`
  - `DDIMScheduler`
  - 512×512 預設解析度
- 將 LLM 任務透過 OpenRouter 外包，避免本地 GPU 同時負擔文字模型與影像模型。
- 形成混合式推論策略：
  - 線上 LLM 處理文字生成
  - 本地 GPU 專注 SD 1.5 + ControlNet

---

### 階段四：Gradio Web UI 封裝與自動輪詢

**目標**
- 將後端能力包裝為可操作的前端介面。
- 讓使用者能在網頁上完成整個上傳、生成、查看結果流程。

**引導 Prompt 紀錄**
> 「請在專案中建立一個 `app.py`，使用 Gradio 建立前端網頁 App。UI 介面需要包含圖片上傳區、文字輸入框、`num_variants` 滑桿與按鈕。按鈕點擊後先打 presign 再打 submit，並自動輪詢後端進度條與 Logs。」

**Agent 回應重點**
- 建立 Gradio `Blocks` 介面。
- 前端流程包含：
  - 上傳草圖
  - 輸入設計概念
  - 選擇生成變體數量
  - 點擊生成
- 實作自動輪詢：
  - 定期查詢 `GET /api/v1/jobs/{job_id}`
  - 即時更新 Progress Bar
  - 顯示 Logs
  - 完成後顯示生成結果
- 後續修正：
  - 修正 `async` 與 Gradio callback 相容性問題
  - 改用同步 `httpx.Client`
  - 將結果展示改為 `gr.Gallery`
  - 修正本地圖片顯示與上傳檔案流程

---

## 3. Agent 協助解決的技術問題

### 問題：本地 2080 Ti 顯存不足，容易 OOM

**核心困難**
- 若同時在本地跑 LLM 與 Diffusion，11GB VRAM 很容易爆掉。
- 直接把文字生成與圖像生成都放在本地 GPU，會造成推論不穩定。

### Agent 提出的混合技術策略

Agent 建議採用「混合式分工」：

- **LLM 任務交給線上 API**
  - 透過 `OpenRouter` 介接 `opencode / big-pickle` 類模型
  - 負責：
    - prompt 擴寫
    - 工業設計語意優化
    - 簡短概念轉專業 SD prompt
- **本地 GPU 保留給 Diffusion**
  - 只讓 RTX 2080 Ti 處理：
    - `Stable Diffusion 1.5`
    - `ControlNet Canny`
  - 搭配：
    - `float16`
    - `attention slicing`
    - 較低 inference steps
    - 512×512 解析度

### 成果
- 成功避開 GPU OOM。
- 將最耗記憶體的 LLM 從本地移出。
- 保留本地 GPU 給真正需要 VRAM 的影像生成任務。
- 整體 pipeline 可以穩定執行與展示。

---

## 4. 結論

本專題在 Agent 協作下，從題目發想到工程拆解、從 API 設計到前後端實作，最後完成了可操作的生成式 AI 系統雛形。  
其中最關鍵的成果，是透過「**OpenRouter 線上 LLM + 本地 SD 1.5 + ControlNet**」的混合架構，成功解決了 RTX 2080 Ti 11GB 的顯存限制問題，讓系統能在有限硬體條件下穩定運作。

如果需要，這份紀錄也可以再整理成：

1. 作業報告版
2. 簡報版
3. 學期成果展示版
