# 🧠 Offline Expert System
### Live Data → Local LLM → Live Flowchart | 100% Offline

---

## Project Structure

```
exptersystem/
├── app.py                        ← Streamlit dashboard (run this)
├── engine.py                     ← Core inference engine
├── requirements.txt              ← All Python dependencies
├── chroma_db/                    ← Auto-created: vector store cache
└── data/
    ├── sample_medical_triage.csv ← Example: Medical domain
    ├── sample_loan_approval.json ← Example: Finance domain
    └── sample_it_helpdesk.txt    ← Example: IT support domain
```

---

## Quick Start

### 1. Install Ollama + pull a model
```powershell
# Download from: https://ollama.com/download
# Then pull a model (one-time, ~5 GB):
ollama pull llama3:8b
# Lighter alternative (~4 GB):
ollama pull mistral:7b
```

### 2. Set up Python environment
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launch the app
```powershell
streamlit run app.py
```
Opens at **http://localhost:8501** — fully offline.

---

## Test Without UI (CLI)
```powershell
# Test with the included sample files
python engine.py --file data/sample_medical_triage.csv
python engine.py --file data/sample_loan_approval.json
python engine.py --file data/sample_it_helpdesk.txt

# Custom query
python engine.py --file data/sample_it_helpdesk.txt --query "Show the escalation path"
```

---

## Swapping Domains (No Code Changes Needed)

| Drop-in Your File | System Becomes |
|---|---|
| Medical triage rules (CSV) | Diagnosis flowchart assistant |
| IT helpdesk procedures (TXT) | IT support decision tree |
| Loan approval rules (JSON) | Credit decision flowchart |
| Manufacturing QC steps (CSV) | Quality control flow |
| Legal contract clauses (TXT) | Contract review mapper |

Just upload any new file in the Streamlit sidebar — the system re-indexes and regenerates instantly.

---

## Hardware Requirements

| RAM | Recommended Model |
|---|---|
| 8 GB VRAM (GPU) | `llama3:8b` |
| 8 GB RAM (CPU) | `mistral:7b` |
| 4-8 GB RAM (CPU) | `phi3:mini` |

---

## Privacy
```
✅ No data leaves your machine
✅ Works offline / airplane mode
✅ Zero telemetry
```
