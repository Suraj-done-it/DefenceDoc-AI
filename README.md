# DefenceDoc-AI

Offline-first prototype for extracting text from public, unclassified procurement PDFs, detecting procurement acronyms, and producing source-traceable extractive summaries.

## Current implementation
- `app.py`: Streamlit PDF-upload interface.
- `src/pdf_extractor.py`: selectable text extraction from text-based PDFs with page markers.
- `src/acronym_expander.py`: local acronym-registry lookup and contextual acronym suggestions.
- `src/summarizer.py`: extractive sentence selection; selected sentences are taken from the source text and displayed with page references.
- `src/slm_inference.py`: separate inference entry point for the local Qwen3-0.6B LoRA adapter.
- `training/train_lora.py`: LoRA training script; `training/train.jsonl` is the training data.
- `training/test_offline.py`: offline test script.
- `data/acronyms.json`: local acronym registry.

## Model status
The Colab project directory contained a Qwen3-0.6B LoRA adapter folder at `models/defencedoc-qwen3-0.6b-lora`, including `adapter_config.json`, `adapter_model.safetensors`, tokenizer files, and checkpoint folders. The separate inference script was run successfully and printed a generated response for an Acceptance of Necessity (AoN) example.

This is an inference smoke test, not a formal benchmark. Do not interpret it as proof of accuracy. The Streamlit PDF workflow shown in the demo uses the local registry/context matcher and extractive summarizer; the separate SLM inference script is not claimed to be fully integrated into every Streamlit feature.

## Run the Streamlit prototype
Use Python 3.10+.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a text-based PDF. The interface displays detected acronyms, an extractive summary with page references, and the extracted text.

## Run the local SLM inference test
Install the dependencies listed in `training/requirements-training.txt`, then run from the project root:

```bash
python src/slm_inference.py
```

The script expects the adapter/model files at the path configured inside the script. Adjust that path if your local folder differs. The model weights may be too large for GitHub; submit them as a separate archive or provide an accessible download location if required.

## Evaluation
`docs/defencedocai_test_set_100.csv` is a 100-item synthetic test set. It is a prepared test set, not a claim that all 100 cases have passed. Review expected behavior against the exact local acronym registry before reporting scores.

No formal precision/recall/F1, expansion accuracy, hallucination rate, latency, memory, or quantisation benchmark is claimed in this submission. Record measured results only.

## Safety and limitations
- Use only public, unclassified documents.
- Verify provisional/context-derived expansions against official sources.
- Extractive summaries can omit important context.
- Scanned PDFs, complex tables, headers/footers, and long documents need additional validation.
- Do not use for classified, operational, legal, safety-critical, or real procurement decisions. Human review is required.

## AI assistance disclosure
AI coding assistance was used for debugging guidance, code review, documentation drafting, and synthetic test-case generation. The project owner must review and be able to explain all submitted code.
