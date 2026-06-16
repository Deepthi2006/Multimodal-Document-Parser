import io
import os
from PIL import Image
import pytesseract
import google.generativeai as genai

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


# ============================================
# Helper: Correct Gemini Generate Function
# ============================================
def gemini_generate(prompt, image_bytes=None, multimodal=False):
    """
    Wrapper for generating content with Gemini.
    multimodal = True → uses gemini-2.5-flash-image
    multimodal = False → uses gemini-flash-latest
    """
    model_name = "gemini-2.5-flash-image" if multimodal else "gemini-flash-latest"
    model = genai.GenerativeModel(model_name=model_name)

    if image_bytes:
        img = Image.open(io.BytesIO(image_bytes))
        response = model.generate_content([prompt, img], stream=False)
    else:
        response = model.generate_content(prompt, stream=False)

    return response.text.strip()


# ============================================
# OCR Processing
# ============================================
def ocr_image_bytes(image_bytes: bytes) -> str:
    try:
        img = Image.open(io.BytesIO(image_bytes))
        return pytesseract.image_to_string(img).strip()
    except Exception as e:
        return f"(OCR ERROR: {e})"


# ============================================
# Vision Analysis (Dashboard KPIs)
# ============================================
def vision_analyze(image_bytes: bytes) -> str:
    prompt = """
You are an enterprise dashboard analyst.

Extract ONLY accurate insights from the image:
- CSAT
- CES
- NPS
- Promoters / Passives / Detractors
- Response Time
- KPI values
- Charts / Trends / Colors meaning
- Any warnings if metrics are poor

Do NOT hallucinate. Only describe what the image truly contains.
"""
    try:
        return gemini_generate(prompt, image_bytes, multimodal=True)
    except Exception as e:
        return f"(VISION ERROR: {e})"


# ============================================
# Full Image Processing (OCR + Vision + Summary)
# ============================================
def process_image(image_bytes: bytes):
    # OCR extraction
    ocr_text = ocr_image_bytes(image_bytes)

    # Vision extraction
    vision_text = vision_analyze(image_bytes)

    # Expand summary length (200–350 words)
    summary_prompt = f"""
You are summarizing a professional dashboard used in software and business teams.

OCR TEXT:
{ocr_text}

VISION ANALYSIS:
{vision_text}

Write a complete structured summary including:

1. Executive Summary  
2. KPI Breakdown (CSAT, CES, NPS, Effort, Response Time)  
3. Trends visible in the charts  
4. Risks / warnings / anomalies  
5. Insights for engineering & product teams  
6. Actionable recommendations  

Requirements:
- Write 200–350 words
- No short summaries
- Meaningful, clear explanations
- No hallucination
- Use only the data available from OCR + Vision
"""

    try:
        summary = gemini_generate(summary_prompt)
    except Exception as e:
        summary = f"(Summary Error: {e})"

    return {
        "ocr_text": ocr_text,
        "vision_text": vision_text,
        "summary": summary,
    }
