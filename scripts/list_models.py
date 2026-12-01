"""Show which Gemini models your API key can call, newest first. Use it to pick GEMINI_MODEL.

    GEMINI_API_KEY=... python scripts/list_models.py
"""
import os
import sys

from google import genai

key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not key:
    sys.exit("Set GEMINI_API_KEY first (or put it in .env and `export $(cat .env | xargs)`).")

client = genai.Client(api_key=key)
names = sorted(
    m.name.removeprefix("models/")
    for m in client.models.list()
    if "generateContent" in (m.supported_actions or [])
)
print("Models that support generateContent (use for GEMINI_MODEL):")
for n in names:
    print("  ", n)
emb = sorted(m.name.removeprefix("models/") for m in client.models.list()
             if "embedContent" in (m.supported_actions or []))
print("\nModels that support embedContent (use for EMBEDDING_MODEL):")
for n in emb:
    print("  ", n)
