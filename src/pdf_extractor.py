"""PDF text extraction. Scanned PDFs need OCR and are flagged when text is absent."""
from pathlib import Path
import fitz

def extract_pdf(path: str | Path) -> dict:
    doc = fitz.open(path)
    pages = []
    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True).strip()
        pages.append({"page": page_number, "text": text})
    full_text = "\n\n".join(
        f"[Page {p['page']}]\n{p['text']}" for p in pages if p["text"]
    )
    empty_pages = [p["page"] for p in pages if not p["text"]]
    return {
        "filename": Path(path).name,
        "page_count": len(doc),
        "pages": pages,
        "text": full_text,
        "empty_pages": empty_pages,
        "needs_ocr": len(empty_pages) > 0
    }
