from typing import List, Optional, Tuple, Dict, Any
from uuid import uuid4
from datetime import datetime
import os
import asyncio
import random
import sys
import httpx
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, DDIMScheduler
from PIL import Image
import cv2
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi import UploadFile, File
from pydantic import BaseModel, Field

app = FastAPI(title="Sketch-to-Product API (MVP)")

# In-memory mock stores
ASSET_STORE: Dict[str, Dict[str, Any]] = {}
JOB_STORE: Dict[str, Dict[str, Any]] = {}

# 設定 device 與 output 目錄
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = Path("./outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# 環境變數
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
BACKEND_URL = "http://localhost:8000"


class PresignRequest(BaseModel):
    filename: str = Field(..., example="sketch.png")
    content_type: str = Field(..., example="image/png")
    user_id: Optional[str] = Field(None, example="u123")


class PresignResponse(BaseModel):
    upload_url: str
    asset_id: str
    s3_url: str


class ControlSpec(BaseModel):
    type: str = Field(..., example="edge")
    control_image_url: Optional[str] = Field(None, example="s3://bucket/control.png")
    weight: Optional[float] = Field(0.9, example=0.9)


class JobSubmitRequest(BaseModel):
    user_id: str = Field(..., example="u123")
    asset_id: str = Field(..., example="a123")
    prompt: str = Field(..., example="Modern wooden stool, ergonomic")
    control: Optional[ControlSpec] = None
    style_id: Optional[str] = Field(None, example="style_lora_42")
    num_variants: int = Field(3, ge=1, le=10)
    resolution: Tuple[int, int] = Field((512, 512))
    guidance_scale: float = Field(7.5)
    seed: Optional[int] = None
    callback_url: Optional[str] = None


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    estimated_seconds: int


class VariantResult(BaseModel):
    variant_id: str
    s3_url: str
    width: int
    height: int
    seed: Optional[int]


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    results: List[VariantResult] = Field(default_factory=list)
    logs: List[str] = Field(default_factory=list)


class PromptIterateRequest(BaseModel):
    prompt: str
    goal: Optional[str] = Field(None, example="make it more minimal and manufacturable")
    context_ids: Optional[List[str]] = None


class PromptIterateResponse(BaseModel):
    suggested_prompts: List[str]
    explanations: List[str]


# Optional Celery stub: if CELERY_BROKER_URL is set, user can configure real Celery.
CELERY_BROKER = os.getenv("CELERY_BROKER_URL")
celery_app = None
try:
    if CELERY_BROKER:
        from celery import Celery

        celery_app = Celery("tasks", broker=CELERY_BROKER)
except Exception:
    celery_app = None


# ============ LLM Prompt Optimization (via OpenRouter) ============

async def optimize_prompt_with_llm(base_prompt: str) -> str:
    """
    呼叫 LLM (OpenRouter) 將使用者 prompt 擴寫成適合 SD 1.5 的專業工業設計 prompt。
    """
    if not OPENROUTER_API_KEY:
        # Fallback: 簡單的本地 prompt 擴寫
        refined = (
            base_prompt + 
            ", professional industrial design, high quality, detailed, "
            "realistic materials, professional product photography, studio lighting"
        )
        return refined
    
    system_prompt = """你是一位資深工業設計與視覺化專家。你的任務是將用戶的簡短設計概念轉換成一個詳細、專業的 Stable Diffusion 文字提示詞 (prompt)。

要求：
1. 使用英文
2. 包含材料、風格、品質描述符
3. 適合 Stable Diffusion 1.5 模型的輸入
4. 字數在 50-150 字之間
5. 以逗號分隔關鍵詞
6. 不要使用方括號或特殊 LLM 指令

例如：
- 輸入：wooden stool
- 輸出：minimalist wooden stool, ergonomic design, natural oak wood, scandinavian style, industrial aesthetic, 3D render, product photography, high quality, professional lighting

現在請為以下設計概念生成 SD prompt："""

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "HTTP-Referer": "http://localhost:8000",
                },
                json={
                    "model": "openai/gpt-3.5-turbo",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": base_prompt},
                    ],
                    "temperature": 0.7,
                    "max_tokens": 150,
                },
            )
            response.raise_for_status()
            result = response.json()
            refined_prompt = result["choices"][0]["message"]["content"].strip()
            return refined_prompt
    except Exception as e:
        print(f"LLM API error: {e}, using fallback prompt")
        # Fallback
        return (
            base_prompt + 
            ", professional industrial design, high quality, detailed, "
            "realistic materials, professional product photography, studio lighting"
        )


# ============ ControlNet Image Preparation ============

def prepare_control_image(image_path: str, control_type: str = "edge") -> Image.Image:
    """
    從圖片提取控制條件 (edge, depth, pose 等)。
    這裡以 Canny edge detection 為例。
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"無法讀取圖片：{image_path}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if control_type == "edge":
        # Canny edge detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        control_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    elif control_type == "depth":
        # 簡化的深度圖：使用 Laplacian 邊界檢測
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        depth = cv2.Laplacian(gray, cv2.CV_32F)
        depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        control_img = cv2.cvtColor(depth, cv2.COLOR_GRAY2RGB)
    else:
        # Default: 使用原始影像
        control_img = img_rgb
    
    # 轉換為 PIL Image 並調整大小
    control_pil = Image.fromarray(control_img)
    return control_pil


# ============ Diffusion Image Generation ============

async def generate_image_with_diffusion(
    prompt: str,
    control_image: Optional[Image.Image] = None,
    control_type: str = "edge",
    guidance_scale: float = 7.5,
    num_inference_steps: int = 20,
    seed: Optional[int] = None,
    resolution: Tuple[int, int] = (512, 512),
    job_id: str = "",
    variant_idx: int = 0,
) -> Tuple[Image.Image, int]:
    """
    使用 Stable Diffusion 1.5 + ControlNet 生成影像。
    針對 RTX 2080 Ti (11GB VRAM) 進行最佳化。
    """
    if seed is None:
        seed = random.randint(1, 2 ** 30)
    
    torch.manual_seed(seed)
    
    try:
        # 載入 ControlNet 模型
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=torch.float16,
        )
        
        # 載入 Stable Diffusion 1.5 pipeline + ControlNet
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet,
            torch_dtype=torch.float16,
        )
        
        # 移到 GPU 並套用記憶體最佳化
        pipe = pipe.to(DEVICE)
        pipe.enable_attention_slicing()  # 降低 VRAM
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        
        # 準備控制影像
        if control_image is not None:
            control_image = control_image.resize(resolution)
        else:
            # 如無控制影像，生成白色佔位符
            control_image = Image.new("RGB", resolution, color="white")
        
        # 執行推論（使用上下文管理器自動清理 GPU 記憶體）
        with torch.no_grad():
            output = pipe(
                prompt=prompt,
                image=control_image,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=0.5,
                height=resolution[1],
                width=resolution[0],
            )
            generated_image = output.images[0]
        
        # 清理 GPU 記憶體
        del pipe
        del controlnet
        torch.cuda.empty_cache()
        
        return generated_image, seed
    
    except Exception as e:
        print(f"生成失敗：{e}")
        # Fallback: 生成隨機色塊圖片（debug 用）
        fallback_img = Image.new("RGB", resolution, color=(
            random.randint(100, 200),
            random.randint(100, 200),
            random.randint(100, 200),
        ))
        return fallback_img, seed


# ============ Job Processing Worker ============

async def process_job(job_id: str):
    """
    主要背景任務：
    1. 優化 LLM prompt
    2. 準備控制影像
    3. 生成 Diffusion 圖片
    4. 儲存結果
    """
    job = JOB_STORE.get(job_id)
    if not job:
        return

    async def update(progress: float, message: str):
        job["progress"] = round(progress, 3)
        job.setdefault("logs", []).append(f"{datetime.utcnow().isoformat()} - {message}")

    # 初始化
    job["status"] = "running"
    await update(0.01, "🚀 Worker 啟動：準備資源")

    try:
        # Step 1: LLM Prompt 優化
        print(f"[{job_id}] LLM Prompt 優化中...")
        await update(0.05, "📝 LLM 優化 prompt 中...")
        base_prompt = job.get("prompt", "")
        refined_prompt = await optimize_prompt_with_llm(base_prompt)
        await update(0.15, f"✅ 優化完成：{refined_prompt[:100]}...")

        # Step 2: 準備控制影像
        print(f"[{job_id}] 準備控制影像...")
        control_image = None
        control_type = "edge"
        asset_id = job.get("asset_id")
        asset = ASSET_STORE.get(asset_id) if asset_id else None

        if job.get("control"):
            control_type = job["control"].get("type", "edge")

        if asset and asset.get("file_path"):
            source_file_path = asset["file_path"]
            if not os.path.isabs(source_file_path):
                source_file_path = str((Path(__file__).resolve().parent / source_file_path).resolve())
            await update(0.25, f"📐 控制影像準備 ({control_type})...")
            control_image = prepare_control_image(source_file_path, control_type)
            await update(0.28, f"✅ 控制影像已建立：{source_file_path}")
        else:
            await update(0.25, "⚠️ 找不到上傳草圖，將使用預設白圖作為控制影像")

        # Step 3: Diffusion 生成各變體
        variants = []
        num_variants = int(job.get("num_variants", 1))
        resolution = job.get("resolution", (512, 512))
        guidance_scale = job.get("guidance_scale", 7.5)
        seed = job.get("seed")

        print(f"[{job_id}] 生成 {num_variants} 個變體...")
        for vi in range(num_variants):
            print(f"[{job_id}] 生成變體 {vi+1}/{num_variants}...")
            await update(0.30 + (vi / num_variants) * 0.5, f"🎨 生成變體 {vi+1}/{num_variants}...")
            
            # 設定 seed（若用戶未指定，則每個變體使用不同 seed）
            variant_seed = (seed + vi) if seed else None
            
            # 呼叫 Diffusion
            try:
                gen_img, used_seed = await generate_image_with_diffusion(
                    prompt=refined_prompt,
                    control_image=control_image,
                    control_type=control_type,
                    guidance_scale=guidance_scale,
                    num_inference_steps=20,  # 降低步數以避免 OOM
                    seed=variant_seed,
                    resolution=resolution,
                    job_id=job_id,
                    variant_idx=vi,
                )
                
                # 儲存圖片到本地
                variant_id = f"{job_id}_v{vi+1}"
                output_path = OUTPUT_DIR / f"{variant_id}.png"
                gen_img.save(output_path)
                print(f"[{job_id}] 已儲存：{output_path}")
                
                # 記錄結果
                variants.append({
                    "variant_id": variant_id,
                    "s3_url": f"file://{output_path.absolute()}",
                    "width": resolution[0],
                    "height": resolution[1],
                    "seed": used_seed,
                })
                
            except Exception as e:
                print(f"[{job_id}] 變體 {vi+1} 生成失敗：{e}")
                await update(0.30 + (vi / num_variants) * 0.5, f"❌ 變體 {vi+1} 生成失敗：{str(e)[:50]}")

        # Step 4: 完成
        job["results"] = variants
        job["status"] = "succeeded"
        job["progress"] = 1.0
        await update(1.0, f"✨ 工作完成！已生成 {len(variants)} 個變體")
        print(f"[{job_id}] ✓ 完成")

    except Exception as e:
        print(f"[{job_id}] ✗ 錯誤：{e}")
        job["status"] = "failed"
        await update(0.0, f"❌ 工作失敗：{str(e)}")


def enqueue_local_job(job_id: str):
    # Schedule async background processing
    loop = asyncio.get_event_loop()
    # If running inside uvicorn with asyncio loop, create_task is fine
    try:
        loop.create_task(process_job(job_id))
    except RuntimeError:
        # If no running loop, start one in a thread
        import threading

        def runner():
            asyncio.run(process_job(job_id))

        t = threading.Thread(target=runner, daemon=True)
        t.start()


@app.post("/api/v1/uploads/presign", response_model=PresignResponse)
async def presign_upload(req: PresignRequest):
    """取得上傳 URL"""
    asset_id = f"asset_{uuid4().hex[:8]}"
    local_path = OUTPUT_DIR / f"uploads/{asset_id}"
    local_path.mkdir(parents=True, exist_ok=True)
    file_path = local_path / req.filename
    
    ASSET_STORE[asset_id] = {
        "asset_id": asset_id,
        "filename": req.filename,
        "content_type": req.content_type,
        "s3_url": f"file://{file_path.absolute()}",
        "file_path": str(file_path),
        "user_id": req.user_id,
        "created_at": datetime.utcnow().isoformat(),
    }

    # Mock presign URL (實作中可使用真實 S3 presign)
    upload_url = f"http://localhost:8000/api/v1/uploads/{asset_id}/upload"
    return PresignResponse(upload_url=upload_url, asset_id=asset_id, s3_url=f"file://{file_path.absolute()}")


@app.post("/api/v1/uploads/{asset_id}/upload")
async def upload_asset(asset_id: str, file: UploadFile = File(...)):
    asset = ASSET_STORE.get(asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="asset_id not found")

    file_path = Path(asset["file_path"])
    file_path.parent.mkdir(parents=True, exist_ok=True)

    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    asset["uploaded"] = True
    asset["uploaded_at"] = datetime.utcnow().isoformat()
    asset["size_bytes"] = len(contents)

    return {
        "asset_id": asset_id,
        "file_path": str(file_path.resolve()),
        "status": "uploaded",
        "size_bytes": len(contents),
    }


@app.post("/api/v1/jobs/submit", response_model=JobSubmitResponse)
async def submit_job(req: JobSubmitRequest):
    # Basic validation (mock)
    if req.asset_id not in ASSET_STORE:
        raise HTTPException(status_code=404, detail="asset_id not found (upload first)")

    job_id = f"job_{uuid4().hex[:10]}"
    job_entry = {
        "job_id": job_id,
        "user_id": req.user_id,
        "asset_id": req.asset_id,
        "prompt": req.prompt,
        "control": req.control.dict() if req.control else None,
        "style_id": req.style_id,
        "num_variants": req.num_variants,
        "resolution": req.resolution,
        "guidance_scale": req.guidance_scale,
        "seed": req.seed,
        "callback_url": req.callback_url,
        "status": "queued",
        "progress": 0.0,
        "results": [],
        "logs": ["Job accepted and queued (mock)."],
        "created_at": datetime.utcnow().isoformat(),
    }

    JOB_STORE[job_id] = job_entry

    # Enqueue local worker to process the job in background (mocked behavior)
    enqueue_local_job(job_id)

    # If Celery is configured, user may want to dispatch to Celery as well (stub)
    if celery_app is not None:
        try:
            # This is a stub: a real Celery worker would run separately.
            # celery_app.send_task('main.process_job', args=[job_id])
            job_entry.setdefault("logs", []).append("Celery available: task dispatch stubbed (not executed)")
        except Exception:
            job_entry.setdefault("logs", []).append("Celery dispatch failed (stub)")

    estimated_seconds = 60 * req.num_variants
    return JobSubmitResponse(job_id=job_id, status="queued", estimated_seconds=estimated_seconds)


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    job = JOB_STORE.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job_id not found")

    variants = []
    for v in job.get("results", []):
        variants.append(VariantResult(**v))

    return JobStatusResponse(
        job_id=job_id,
        status=job.get("status", "queued"),
        progress=job.get("progress", 0.0),
        results=variants,
        logs=job.get("logs", []),
    )


@app.post("/api/v1/prompt/iterate", response_model=PromptIterateResponse)
async def prompt_iterate(req: PromptIterateRequest):
    base = req.prompt.strip()
    suggestions = []
    explanations = []

    # Simple mock prompt rewrites
    suggestions.append(base + ", minimalist, manufacturable, fast to assemble")
    explanations.append("Add constraints for manufacturability and minimalism.")

    suggestions.append(base + ", emphasize ergonomic curves, warm wood finish")
    explanations.append("Focuses on ergonomics and a specific material finish for visuals.")

    return PromptIterateResponse(suggested_prompts=suggestions, explanations=explanations)


if __name__ == "__main__":
    import uvicorn
    
    print(f"🚀 使用 Device: {DEVICE}")
    print(f"📁 輸出目錄: {OUTPUT_DIR}")
    if DEVICE == "cuda":
        print(f"🎮 GPU 顯存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
