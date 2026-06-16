# document_processor.py

from typing import List, Tuple
import io
import re

import fitz  # PyMuPDF
from PIL import Image
import pytesseract


def extract_from_pdf(file_bytes: bytes) -> Tuple[str, List[bytes]]:
    """
    Extract text and images from a PDF.
    """
    text_parts: List[str] = []
    images: List[bytes] = []

    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            page_text = page.get_text("text") or ""
            if page_text.strip():
                text_parts.append(page_text)

            for img in page.get_images(full=True):
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                if pix.n > 4:  
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                img_bytes = pix.tobytes("png")
                images.append(img_bytes)

    return "\n".join(text_parts), images


def extract_from_image(file_bytes: bytes) -> Tuple[str, List[bytes]]:
    """
    Treat single image upload as: (text="", images=[img])
    """
    Image.open(io.BytesIO(file_bytes))
    return "", [file_bytes]


def ocr_image(image_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(image_bytes))
    txt = pytesseract.image_to_string(img)
    return txt or ""


def ocr_images(images: List[bytes]) -> List[str]:
    results = []
    for img in images:
        try:
            results.append(ocr_image(img))
        except Exception:
            results.append("")
    return results


def chunk_text(text: str, max_chars: int = 1200) -> List[str]:
    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current.strip())
            if len(para) > max_chars:
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i:i + max_chars].strip())
                current = ""
            else:
                current = para

    if current.strip():
        chunks.append(current.strip())

    return chunks
