import time
import httpx
import sys

BASE = "http://localhost:8000"

def main():
    client = httpx.Client(timeout=10.0)

    print("1) Requesting presigned upload URL...")
    r = client.post(f"{BASE}/api/v1/uploads/presign", json={
        "filename": "sketch.png",
        "content_type": "image/png",
        "user_id": "test_user",
    })
    r.raise_for_status()
    presign = r.json()
    asset_id = presign.get("asset_id")
    print("  -> asset_id:", asset_id)

    print("2) Submitting job...")
    job_req = {
        "user_id": "test_user",
        "asset_id": asset_id,
        "prompt": "Test: modern wooden stool, ergonomic",
        "num_variants": 2,
    }
    r = client.post(f"{BASE}/api/v1/jobs/submit", json=job_req)
    r.raise_for_status()
    job_resp = r.json()
    job_id = job_resp.get("job_id")
    print("  -> job_id:", job_id)

    print("3) Polling job status every 2s until completion...")
    start = time.time()
    max_wait = 300  # seconds
    last_logs_len = 0

    while True:
        r = client.get(f"{BASE}/api/v1/jobs/{job_id}")
        r.raise_for_status()
        data = r.json()
        status = data.get("status")
        progress = data.get("progress")
        logs = data.get("logs") or []

        print(f"[{time.strftime('%X')}] status={status} progress={progress}")
        # print any new logs
        for line in logs[last_logs_len:]:
            print("  LOG:", line)
        last_logs_len = len(logs)

        if status in ("succeeded", "failed"):
            print("Final status:", status)
            print("Results:")
            for res in data.get("results", []):
                print(" ", res)
            break

        if time.time() - start > max_wait:
            print("Timed out waiting for job to finish")
            sys.exit(2)

        time.sleep(2)

    client.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Error during test:", e)
        raise
