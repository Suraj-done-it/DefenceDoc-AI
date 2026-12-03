# DefenceDoc AI

Offline-first prototype for the Promact Defence SLM assignment.

## Current scope

- Extract selectable text from PDFs using PyMuPDF.
- Detect candidate acronyms from a local JSON registry.
- Refuse to present provisional/unverified expansions as confirmed facts.
- Produce an extractive summary by selecting source sentences and retaining page numbers.
- Streamlit interface for PDF upload and manual acronym lookup.

## Important implementation honesty

This version is a **baseline prototype**, not a fine-tuned Small Language Model.
The acronym entries in `data/acronyms.json` are provisional and must be checked
against authoritative public defence procurement documents before being marked
`verified`. The summariser selects verbatim sentences; it does not generate
paraphrased summaries. OCR, table-structure recovery, model fine-tuning,
quantisation and a fully bundled offline model are not implemented yet.

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Test

```bash
pytest -q
```

## Data governance

For each future acronym entry, record:
- exact expansion
- domain/context
- source title and public URL
- page/section reference
- verification status
- licence or reuse conditions

Keep evaluation documents separate from any future training data. Do not add
classified, personal, or sensitive records.

## Planned work

1. Source-verify acronym entries and expand the dataset.
2. Improve PDF layout/table extraction and add OCR only if permitted/needed.
3. Add a small open-weight model (<=3B parameters) for offline inference.
4. Fine-tune with LoRA/QLoRA only after preparing a licensed, clean dataset.
5. Quantise and benchmark memory, latency and quality.
6. Build a 100-item held-out evaluation set.
7. Add claim-level evidence checks and refusal tests.
