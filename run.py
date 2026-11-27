
import subprocess
import sys
import time
import requests

BACKEND_URL = "http://127.0.0.1:8000"
FRONTEND_URL = "http://localhost:8501"

backend = None
frontend = None

try:
    print("\n===================================")
    print("       AI VISION STARTING")
    print("===================================\n")

    print("[1/2] Starting FastAPI backend...")

    backend = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000"
        ]
    )

    # Wait until FastAPI responds.
    for attempt in range(30):

        if backend.poll() is not None:
            raise RuntimeError(
                "FastAPI stopped unexpectedly. "
                "Check the error printed above."
            )

        try:
            response = requests.get(
                BACKEND_URL + "/health",
                timeout=2
            )

            if response.status_code == 200:
                print("[SUCCESS] FastAPI is running.")
                break

        except requests.RequestException:
            pass

        time.sleep(1)

    else:
        raise RuntimeError(
            "FastAPI did not become ready within 30 seconds."
        )

    print("\n[2/2] Starting Streamlit frontend...\n")

    frontend = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "frontend/app.py"
        ]
    )

    frontend.wait()

except KeyboardInterrupt:
    print("\nStopping AI Vision...")

except Exception as error:
    print(f"\nSTARTUP ERROR: {error}")

finally:
    if frontend is not None and frontend.poll() is None:
        frontend.terminate()
        frontend.wait()

    if backend is not None and backend.poll() is None:
        backend.terminate()
        backend.wait()

    print("\nAI Vision stopped.")
