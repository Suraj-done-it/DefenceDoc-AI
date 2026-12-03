from pathlib import Path
import tempfile
import streamlit as st

from src.pdf_extractor import extract_pdf
from src.acronym_expander import find_acronyms_in_text, find_acronym
from src.summarizer import extractive_summary

st.set_page_config(page_title="DefenceDoc AI", page_icon="📄", layout="wide")
st.title("DefenceDoc AI")
st.caption("Offline-first prototype for defence procurement documents")

st.info(
    "Prototype status: acronym entries are provisional until source-verified. "
    "Summaries are extractive sentence selections, not outputs from a fine-tuned SLM."
)

uploaded = st.file_uploader("Upload a text-based PDF", type=["pdf"])

if uploaded:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        temp_path = tmp.name
    try:
        result = extract_pdf(temp_path)
        st.success(f"Read {result['page_count']} page(s) from {result['filename']}.")
        if result["needs_ocr"]:
            st.warning(
                f"No selectable text found on page(s): {result['empty_pages']}. "
                "OCR is not implemented in this prototype."
            )

        left, right = st.columns(2)
        with left:
            st.subheader("Acronyms found")
            acronym_results = find_acronyms_in_text(result["text"])
            if acronym_results:
                for item in acronym_results:
                    st.write(f"**{item['acronym']}** — {item['message']}")
                    if item.get("source_title"):
                        st.caption(f"Source: {item['source_title']}")
            else:
                st.write("No acronyms from the local registry were found.")

        with right:
            st.subheader("Evidence-based summary")
            points = extractive_summary(result["text"], max_points=5)
            if points:
                for point in points:
                    st.write(f"- {point['text']} *(Page {point['page']})*")
            else:
                st.warning("No extractable text was found, so a summary cannot be produced.")

        with st.expander("View extracted text"):
            st.text_area("PDF text", result["text"], height=350)
    finally:
        Path(temp_path).unlink(missing_ok=True)

st.divider()
st.subheader("Test an acronym manually")
acronym = st.text_input("Acronym", placeholder="e.g. AoN")
context = st.text_area("Surrounding sentence or paragraph (optional)")
if st.button("Check acronym"):
    if acronym.strip():
        st.json(find_acronym(acronym, context))
    else:
        st.warning("Enter an acronym first.")

st.caption("Do not use this prototype for operational, classified, or high-stakes decisions.")
