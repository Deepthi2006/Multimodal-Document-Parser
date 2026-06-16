# llm_client.py

import os
import base64
from typing import List, Dict, Any
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


class LLMError(Exception):
    pass


# ---- MODEL FIX ----
DEPRECATED = {"llama3-70b-8192", "llama3-70b"}

_raw_text = os.getenv("GROQ_MODEL", "").strip()
_raw_vision = os.getenv("GROQ_VISION_MODEL", "").strip()

if not _raw_text or _raw_text in DEPRECATED:
    GROQ_MODEL = "llama-3.3-70b-versatile"
else:
    GROQ_MODEL = _raw_text

if not _raw_vision or _raw_vision in DEPRECATED:
    GROQ_VISION_MODEL = "llama-3.2-11b-vision-preview"
else:
    GROQ_VISION_MODEL = _raw_vision

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()


_client: Groq | None = None


def get_client():
    global _client
    if not _client:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def _chat(messages):
    try:
        completion = get_client().chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
        )
        return completion.choices[0].message.content
    except Exception as e:
        raise LLMError(f"Groq error: {e}")


# ---------------- Core LLM Tools ----------------

def summarize_document(text: str, image_blocks: List[str]) -> str:
    combined = text or ""
    if image_blocks:
        combined += "\n\n[IMAGE INFO]\n" + "\n\n".join(image_blocks)

    messages = [
        {"role": "system",
         "content": "Summarize for software engineers. Highlight risks, warnings, thresholds."},
        {"role": "user", "content": combined[:20000]},
    ]
    return _chat(messages)


def analyze_images_vs_doc(text: str, image_info: List[str]) -> str:
    if not image_info:
        return "No images provided."

    combined = "\n--- IMAGE BLOCK ---\n".join(image_info)

    messages = [
        {"role": "system",
         "content": "Compare images, OCR and visual details with document. Output WARNING: lines if contradicting."},
        {"role": "user",
         "content": f"[DOC]\n{text[:15000]}\n\n[IMAGES]\n{combined}"}
    ]
    return _chat(messages)


def compare_documents(docs: List[Dict[str, str]]) -> str:
    blocks = []
    for i, d in enumerate(docs):
        blocks.append(
            f"[DOC {i+1}] {d['name']}\nSUMMARY:\n{d['summary']}\n\nTEXT:\n{d['text_slice']}"
        )

    messages = [
        {"role": "system", "content": "Compare documents. Highlight differences. Mark critical issues with WARNING:"},
        {"role": "user", "content": "\n\n---\n\n".join(blocks)},
    ]
    return _chat(messages)


def answer_question_with_context(context: str, question: str, history=None):
    messages = [{"role": "system", "content": "Answer only using context."}]

    if history:
        messages.extend(history[-6:])

    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQ: {question}"})

    return _chat(messages)


def analyze_image_visual(image_bytes: bytes) -> str:
    try:
        b64 = base64.b64encode(image_bytes).decode()
        completion = get_client().chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[
                {"role": "system", "content": "Analyze all visual elements: dashboards, warnings, numbers."},
                {"role": "user",
                 "content": [
                     {"type": "input_text", "text": "Analyze image visually."},
                     {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}
                 ]}
            ],
        )
        return completion.choices[0].message.content
    except Exception as e:
        raise LLMError(f"Vision error: {e}")
