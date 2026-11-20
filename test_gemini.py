"""Standalone Gemini diagnostic: tests each model in the app's fallback chain.

Usage:  .venv\\Scripts\\python test_gemini.py
"""
import os
import time

from dotenv import load_dotenv
from google import genai

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)

PRIMARY   = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
FALLBACKS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite,gemini-flash-lite-latest").split(",") if m.strip()]
CHAIN     = list(dict.fromkeys([PRIMARY, *FALLBACKS]))

api_key = os.getenv("GEMINI_API_KEY")
print(f"SDK: google-genai {genai.__version__}")
print(f"API key loaded: {'yes' if api_key else 'NO'}")
print(f"Chain: {CHAIN}\n")

# No SDK retries, so each line reflects a single real request
client = genai.Client(api_key=api_key, http_options=genai.types.HttpOptions(
    timeout=40_000, retry_options=genai.types.HttpRetryOptions(attempts=1)))

for model in CHAIN:
    t0 = time.time()
    try:
        resp = client.models.generate_content(model=model, contents="Say OK",
                                              config={"max_output_tokens": 200})
        print(f"[SUCCESS] {model}  ({time.time() - t0:.1f}s)  reply={resp.text!r}")
    except Exception as e:
        status = getattr(e, "code", None) or getattr(e, "status_code", None)
        print(f"[FAILURE] {model}  ({time.time() - t0:.1f}s)")
        print(f"    exception: {type(e).__module__}.{type(e).__name__}")
        print(f"    HTTP status: {status}")
        print(f"    message: {e}")

print("\nModels available to this key that support generateContent:")
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        print("   ", m.name)
