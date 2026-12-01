# VeriGuard AI

A small prototype that flags possible AI hallucinations. You paste a **trusted reference text** and an **AI answer**. The answer is split into sentences (claims), and each claim is checked against the reference:

| Label | Meaning |
|---|---|
| SUPPORTED | the reference clearly says it |
| CONTRADICTED | the reference says the opposite (likely hallucination) |
| NOT FOUND | the reference neither confirms nor denies it (unverified) |

The whole answer gets a risk level: **LOW / MEDIUM / HIGH**.

How it works: sentence-transformers (`all-MiniLM-L6-v2`) finds the 3 most similar reference sentences for each claim; an NLI model (`cross-encoder/nli-deberta-v3-small`) judges each one. Rules: contradiction >= 0.50 -> CONTRADICTED; entailment >= 0.70 -> SUPPORTED; otherwise NOT FOUND. Risk score = average of (CONTRADICTED = 1.0, NOT FOUND = 0.5, SUPPORTED = 0). LOW below 0.30, MEDIUM 0.30-0.60, HIGH above 0.60.

> **Limits (be honest in your demo):** this is a prototype. It only judges against the text you give it, not against the real world. A "NOT FOUND" does not mean the claim is false. The 20-claim accuracy check is a smoke test, not a benchmark.

## Requirements (Windows)

- Python 3.10 - 3.12 (3.13 may not have torch wheels yet; if install fails, use 3.12)
- Node.js 18+ (check with `node --version`)
- VS Code, PowerShell

> **First run downloads about 1 GB of models.** Do the first run on good Wi-Fi *before* the demo.

## 1. Backend

Open a PowerShell terminal in VS Code (Terminal > New Terminal):

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

What you should see:
- `(.venv)` appears at the start of your prompt after `activate`.
- `pip install` takes a few minutes (torch is big).
- On `uvicorn` start, the first time it downloads models (progress bars), then: `Application startup complete.` and `Uvicorn running on http://127.0.0.1:8000`.
- If it says `MODEL LOAD FAILED`, the server still starts, but `/check` returns a clear 503 error. It never fakes results. See Troubleshooting.

Open http://localhost:8000/docs - you should see the Swagger page with `/check`, `/samples`, `/health`.
Open http://localhost:8000/health - you should see `"models_loaded": true`.

## 2. Frontend

Open a **second** PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. You should see the VeriGuard AI page. `frontend/.env` already contains `VITE_API_URL=http://localhost:8000`.

## 3. Quick accuracy check

With the backend venv active, in the `backend` folder:

```powershell
python evaluate.py
```

You should see: 3-class accuracy, binary accuracy, precision and recall for "hallucinated" (CONTRADICTED or NOT_FOUND vs SUPPORTED), a confusion count, and a table of mistakes. Report whatever number you get, even if it is low.

## 4. Tests

```powershell
cd backend
pytest -q
```

Sentence-splitting, label-threshold and risk-level tests need no models. The `/check` endpoint tests use the real models; if the models cannot load they are **skipped** (shown as `s`), not faked.

## 5-step demo script

1. Open http://localhost:5173 and say: "AI answers can sound confident and still be wrong. VeriGuard checks an answer against a trusted source."
2. Load sample **Taj Mahal - correct answer**, click **Check for hallucinations**. Expect a green LOW badge and mostly SUPPORTED claims.
3. Load **Taj Mahal - hallucinated answer** (wrong city, wrong year), click Check. Expect amber MEDIUM or red HIGH; point at the CONTRADICTED cards and the evidence sentence.
4. Paste your own short reference and an answer with one extra invented fact. Show that it is flagged NOT FOUND ("unverified"), not "false".
5. Be upfront about limits: it only checks against the text you provide, and it is a prototype, not a guarantee.

## Troubleshooting

**PowerShell says "running scripts is disabled" when you run `.venv\Scripts\activate`**
Run once, then retry: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**"Port already in use" (8000 or 5173)**
Another copy is still running. Close the old terminal (Ctrl+C), or find the process: `netstat -ano | findstr :8000` then `taskkill /PID <number> /F`. Or use another port: `uvicorn main:app --reload --port 8001` and set `VITE_API_URL=http://localhost:8001` in `frontend/.env` (restart `npm run dev`). Note: the backend only allows CORS from http://localhost:5173, so keep the frontend on 5173.

**Browser shows a CORS error / "Failed to fetch"**
Check that the backend is running (open http://localhost:8000/health), the frontend is on exactly http://localhost:5173, and `VITE_API_URL` matches the backend address. After editing `.env`, restart `npm run dev`.

**`MODEL LOAD FAILED` or `/check` returns 503**
Usually no internet or a blocked Hugging Face download. Connect to the internet and restart uvicorn. The `/health` endpoint shows the exact error.

**`pip install torch` fails**
Use Python 3.12 (`py -3.12 -m venv .venv`).

**`npm run build` fails with type errors**
Make sure you ran `npm install` inside the `frontend` folder first.

## Optional later: bigger test

Not included. If you ask, `evaluate.py` can be extended to load 200 rows from FEVER or SciFact on Hugging Face (printing one example first). Labels would come from the dataset itself, never from this app's NLI model.

## Final checklist

Tick these on your own machine (each is a real command you run):

- [ ] Backend starts: `uvicorn main:app --reload` shows "Application startup complete"
- [ ] http://localhost:8000/docs opens
- [ ] A correct sample (e.g. Taj Mahal - correct) gives LOW risk
- [ ] A hallucinated sample (e.g. Taj Mahal - hallucinated) gives MEDIUM or HIGH risk
- [ ] `python evaluate.py` runs and prints accuracy / precision / recall
- [ ] `pytest -q` passes (no failures; endpoint tests not skipped)
- [ ] `npm run build` passes in `frontend`
