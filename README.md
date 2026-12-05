# VeriGuard AI

A small, working **AI hallucination detector**. You paste a trusted *reference text* and an *AI answer*.
Every sentence (claim) of the answer is labelled against the reference:

| Label | Meaning |
|---|---|
| **SUPPORTED** | the reference backs the claim |
| **CONTRADICTED** | the reference says something that conflicts with the claim |
| **NOT FOUND** | the reference does not say enough to verify the claim (not the same as "false") |

The whole answer then gets a risk level: **LOW**, **MEDIUM** or **HIGH**.

## How it works

1. The answer is split into sentences (claims); the reference is split into sentences.
2. **Retrieval:** `all-MiniLM-L6-v2` embeds everything; for each claim the 3 most similar reference sentences are found.
3. **Judging:** the NLI model `cross-encoder/nli-deberta-v3-small` gives entailment / contradiction probabilities.
   - Support = the best entailment of (each evidence sentence read alone) and (the evidence joined in document order with the reference's first sentence, which resolves pronouns like "He built it...").
   - Contradiction = taken only from the joined passage, so one loosely related sentence cannot cause a false alarm.
4. **Rules:** `SUPPORTED` if entailment >= 0.70; else `CONTRADICTED` if contradiction >= 0.50; else `NOT FOUND`.
5. **Risk:** average of claim weights (CONTRADICTED = 1.0, NOT FOUND = 0.5, SUPPORTED = 0). LOW < 0.30, MEDIUM 0.30-0.60, HIGH > 0.60.

If the models fail to load, the API returns a clear error (HTTP 503). It never returns fake results.

**Stack:** FastAPI + PyTorch + sentence-transformers + transformers (backend); React + Vite + TypeScript + Tailwind (frontend).

## Results (honest numbers)

Measured with `python evaluate.py` on 20 hand-written claims (10 true, 10 hallucinated):

| Measure | First version | Final version |
|---|---|---|
| 3-class accuracy | 65.0% (13/20) | **95.0% (19/20)** |
| Hallucinated-vs-not accuracy | 80.0% | **100%** |
| Precision (hallucinated) | 71.4% | **100%** |
| Recall (hallucinated) | 100% | **100%** |

What changed between the two: the first version judged each evidence sentence alone, so sentences with pronouns lost their meaning, and loosely related sentences caused false contradictions. The final version uses the context-aware rule above.

**Limits - please read:**
- Only 20 claims, written by the same person who wrote the passages. This is a **smoke test, not a benchmark**. The fixes are general ideas, not tuned thresholds, but real-world accuracy is unmeasured.
- Remaining known mistake: "Python was created by James Gosling" comes out NOT FOUND instead of CONTRADICTED (it is still flagged as a risk).
- English only, short factual sentences. NOT FOUND means "cannot verify from this reference", not "wrong".
- The models are small and can be wrong; do not use this for decisions that matter.

## Wikipedia mode (experimental, v1.1)

A second tab checks an answer against Wikipedia, so no reference text is needed: for each sentence
the app searches Wikipedia, takes the intro of the top 2 articles, and runs the same checks.

**Known limits:** it is much less reliable than checking against a reference you choose. In my own
test, "The Eiffel Tower was designed by Leonardo da Vinci" was wrongly labelled SUPPORTED because
the search returned loosely related pages. It can miss wrong claims, so treat it as a prototype,
not a verdict. The main mode (your own reference) is the tested one.

## Run it (Windows, PowerShell)

Needs Python 3.10+, Node 18+, and the Microsoft Visual C++ Redistributable (x64) for PyTorch.
The first backend start downloads about 1 GB of models.

**Backend** (terminal 1):
```
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```
Open http://localhost:8000/docs to try the API. `GET /health`, `GET /samples`, `POST /check`.

**Frontend** (terminal 2):
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

**Tests and evaluation** (backend terminal, venv active):
```
python -m pytest -q
python evaluate.py
```
Latest run: 24 tests passed.

## Demo script (2 minutes)

1. Open the page, load a sample, click **Check for hallucinations**: the correct answer shows LOW risk.
2. Load the hallucinated answer for the same sample: MEDIUM/HIGH, with the wrong sentence marked CONTRADICTED.
3. Paste your own reference paragraph and a mixed answer (true sentence, changed fact, unrelated fact): all three labels appear.
4. Say the limits out loud: small test set, English only, NOT FOUND is not "false".

## Troubleshooting

| Problem | Fix |
|---|---|
| `WinError 126 ... shm.dll` | Install the Microsoft Visual C++ Redistributable (x64), restart |
| PowerShell blocks venv activation | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Page shows an error / empty sample list | Backend not ready: wait for "Application startup complete" |
| First start is slow | Models (about 1 GB) are downloading once |
| Git "LF will be replaced by CRLF" | Harmless warning |

## Final checklist

- [x] Backend starts, `/docs` opens
- [x] Correct samples score LOW; hallucinated samples score MEDIUM/HIGH (tested)
- [x] `evaluate.py` runs (95% on the smoke test)
- [x] `pytest` passes (24 tests)
- [x] `npm run build` passes
