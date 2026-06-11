import gradio as gr
import httpx
import time
from typing import Optional
import os
from pathlib import Path

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Gradio 應用的狀態記錄
current_job_id: Optional[str] = None


def upload_and_submit(
    sketch_image,
    design_prompt: str,
    num_variants: int,
    control_type: str = "edge",
    style_id: Optional[str] = None,
):
    """
    主要提交函式（同步）：
    1. 調用 presign 端點取得 asset_id
    2. 調用 submit_job 提交任務
    3. 返回 job_id 與初始進度
    """
    global current_job_id
    
    if sketch_image is None:
        return None, "❌ 錯誤：請上傳一張草圖", "", []
    
    if not design_prompt.strip():
        return None, "❌ 錯誤：請輸入設計概念", "", []
    
    try:
        client = httpx.Client(timeout=10.0)

        # 將 Gradio 上傳的 PIL 圖片轉成 PNG bytes，先真的上傳到後端
        image_path = Path("gradio_sketch.png")
        sketch_image.save(image_path, format="PNG")
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()
        
        # Step 1: 取得 presign URL
        print("Step 1: 請求 presign URL...")
        presign_resp = client.post(
            f"{BACKEND_URL}/api/v1/uploads/presign",
            json={
                "filename": "sketch.png",
                "content_type": "image/png",
                "user_id": "gradio_user",
            },
        )
        presign_resp.raise_for_status()
        presign_data = presign_resp.json()
        asset_id = presign_data.get("asset_id")
        print(f"  → asset_id: {asset_id}")

        upload_resp = client.post(
            f"{BACKEND_URL}/api/v1/uploads/{asset_id}/upload",
            files={"file": ("sketch.png", image_bytes, "image/png")},
        )
        upload_resp.raise_for_status()
        print(f"  → uploaded to file_path: {upload_resp.json().get('file_path')}")

        # Step 2: 提交任務
        print("Step 2: 提交生成任務...")
        submit_req = {
            "user_id": "gradio_user",
            "asset_id": asset_id,
            "prompt": design_prompt.strip(),
            "num_variants": int(num_variants),
            "style_id": style_id,
        }
        if control_type != "none":
            submit_req["control"] = {
                "type": control_type,
                "weight": 0.9,
            }

        submit_resp = client.post(
            f"{BACKEND_URL}/api/v1/jobs/submit",
            json=submit_req,
        )
        submit_resp.raise_for_status()
        submit_data = submit_resp.json()
        job_id = submit_data.get("job_id")
        current_job_id = job_id
        print(f"  → job_id: {job_id}")
        
        client.close()

        return (
            job_id,
            f"✅ 工作已提交！Job ID: {job_id}",
            "開始輪詢狀態...",
            [f"[{time.strftime('%X')}] Job 已提交，開始處理"],
        )

    except Exception as e:
        return None, f"❌ 錯誤：{str(e)}", "", [f"錯誤：{str(e)}"]


def poll_job_status(job_id: str):
    """
    輪詢任務狀態，回傳進度、日誌與結果圖片清單（同步）
    返回：(progress: float, status_text: str, logs: list, result_images: list)
    """
    if not job_id:
        return 0.0, "❌ 無效的 Job ID", [], []

    logs_list = []
    last_result_len = 0
    max_polls = 600  # 最多輪詢 600 次，每次 2 秒 = 20 分鐘
    consecutive_errors = 0
    max_consecutive_errors = 3

    try:
        # 增加超時時間（30 秒，考慮首次模型下載）
        client = httpx.Client(timeout=30.0)
        poll_count = 0
        
        while poll_count < max_polls:
            poll_count += 1
            print(f"[poll #{poll_count}] 輪詢 job {job_id} 的狀態...")
            
            try:
                response = client.get(f"{BACKEND_URL}/api/v1/jobs/{job_id}")
                response.raise_for_status()
                data = response.json()
                consecutive_errors = 0  # 重置錯誤計數

                status = data.get("status", "unknown")
                progress = data.get("progress", 0.0)
                logs = data.get("logs", [])
                results = data.get("results", [])

                # 顯示新增的日誌
                for log_line in logs[last_result_len:]:
                    logs_list.append(f"📝 {log_line}")
                last_result_len = len(logs)

                # 建構狀態文本
                if status == "queued":
                    status_text = f"⏳ 等待中... ({progress*100:.1f}%)"
                elif status == "running":
                    status_text = f"🔄 處理中... ({progress*100:.1f}%)"
                elif status == "succeeded":
                    status_text = f"✅ 完成！({progress*100:.1f}%)"
                elif status == "failed":
                    status_text = f"❌ 失敗"
                else:
                    status_text = f"📊 狀態：{status} ({progress*100:.1f}%)"

                # 如果完成，處理結果
                if status in ("succeeded", "failed"):
                    result_images = []
                    if status == "succeeded" and results:
                        for res in results:
                            file_url = res.get("s3_url", "")
                            # 從 file:// URL 提取本地路徑
                            if file_url.startswith("file://"):
                                local_path = file_url.replace("file://", "")
                                if os.path.exists(local_path):
                                    result_images.append((local_path, res.get("variant_id", "variant")))
                                    print(f"✓ 加載圖片：{local_path}")

                    client.close()
                    return (
                        progress,
                        status_text,
                        logs_list,
                        result_images,
                    )

                # 進度未完成，等待 2 秒後重試
                time.sleep(2.0)
            
            except httpx.TimeoutException:
                consecutive_errors += 1
                print(f"超時錯誤 ({consecutive_errors}/{max_consecutive_errors})，重試...")
                if consecutive_errors >= max_consecutive_errors:
                    logs_list.append(f"❌ 連續 {max_consecutive_errors} 次超時，連接失敗")
                    raise
                time.sleep(2.0)  # 稍等再重試
            
            except Exception as e:
                consecutive_errors += 1
                print(f"查詢錯誤 ({consecutive_errors}/{max_consecutive_errors}): {e}")
                if consecutive_errors >= max_consecutive_errors:
                    logs_list.append(f"❌ 連續查詢失敗：{str(e)}")
                    raise
                time.sleep(2.0)

        client.close()
        return (
            progress,
            f"⏱️ 超時：超過 {max_polls*2} 秒",
            logs_list,
            [],
        )

    except Exception as e:
        logs_list.append(f"❌ 錯誤：{str(e)}")
        return 0.0, f"❌ 輪詢失敗：{str(e)}", logs_list, []
def create_ui():
    """建立 Gradio 介面"""

    with gr.Blocks(title="互動式產品設計助理") as demo:
        gr.Markdown("# 🎨 互動式產品設計助理")
        gr.Markdown("使用 AI 從草圖到產品視覺化 | 結合 LLM + Diffusion 模型")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 1️⃣ 上傳草圖")
                sketch_input = gr.Image(
                    label="上傳你的草圖或參考圖",
                    type="pil",
                )

            with gr.Column():
                gr.Markdown("### 2️⃣ 設計提示詞")
                design_prompt = gr.Textbox(
                    label="設計概念 (例: 現代木製凳子，符合人體工學)",
                    placeholder="描述你想要的產品設計風格、材料、用途等...",
                    lines=4,
                )

        with gr.Row():
            num_variants = gr.Slider(
                label="生成變體數量",
                minimum=1,
                maximum=5,
                value=2,
                step=1,
            )
            control_type = gr.Dropdown(
                label="控制條件類型",
                choices=["none", "edge", "depth", "pose"],
                value="edge",
            )
            style_id = gr.Textbox(
                label="風格 ID (選填)",
                placeholder="例如: style_lora_42，用於快速套用品牌風格",
            )

        submit_btn = gr.Button(
            "🚀 開始生成",
            scale=2,
            variant="primary",
        )

        gr.Markdown("---")
        gr.Markdown("### 3️⃣ 生成進度")

        with gr.Row():
            progress_bar = gr.Slider(
                label="進度",
                minimum=0,
                maximum=1.0,
                value=0.0,
                interactive=False,
            )
            status_text = gr.Textbox(
                label="狀態",
                value="就緒",
                interactive=False,
            )

        logs_display = gr.Textbox(
            label="日誌輸出",
            lines=6,
            interactive=False,
            max_lines=10,
        )

        gr.Markdown("### 4️⃣ 生成結果")
        results_gallery = gr.Gallery(
            label="生成的產品變體",
            show_label=True,
            elem_id="gallery",
            columns=2,
            rows=2,
        )

        job_id_state = gr.State(value=None)

        def on_submit_clicked(sketch, prompt, n_var, ctrl_type, style):
            """提交任務的回調（同步）"""
            job_id, submit_msg, poll_msg, initial_logs = upload_and_submit(
                sketch, prompt, n_var, ctrl_type, style
            )

            if job_id is None:
                return (
                    0.0,
                    submit_msg,
                    "\n".join(initial_logs),
                    [],
                    job_id_state,
                )

            progress, status, logs, result_images = poll_job_status(job_id)

            logs_text = "\n".join(logs) if logs else poll_msg

            return (
                progress,
                status,
                logs_text,
                result_images,
                job_id,
            )

        submit_btn.click(
            fn=on_submit_clicked,
            inputs=[
                sketch_input,
                design_prompt,
                num_variants,
                control_type,
                style_id,
            ],
            outputs=[
                progress_bar,
                status_text,
                logs_display,
                results_gallery,
                job_id_state,
            ],
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
    )
