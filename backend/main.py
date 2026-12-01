"""VeriGuard AI - a small hallucination checker.

Checks each sentence (claim) of an AI answer against a trusted reference text
using sentence embeddings (to find evidence) and an NLI model (to judge it).
"""
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

CONTRADICTION_THRESHOLD = 0.50
ENTAILMENT_THRESHOLD = 0.70
TOP_K = 3

DATA_DIR = Path(__file__).parent / "data"

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NOT_FOUND = "NOT FOUND"


# ---------------------------------------------------------------------------
# Pure logic (no models needed - easy to unit test)
# ---------------------------------------------------------------------------
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences. Simple regex splitter; good enough for a prototype."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts = _SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def decide_label(entailment: float, contradiction: float) -> str:
    """Apply the label rules. Clear support wins; otherwise a contradiction; otherwise NOT FOUND."""
    if entailment >= ENTAILMENT_THRESHOLD:
        return SUPPORTED
    if contradiction >= CONTRADICTION_THRESHOLD:
        return CONTRADICTED
    return NOT_FOUND


def risk_score(labels: List[str]) -> float:
    """Average of per-claim weights: CONTRADICTED=1.0, NOT FOUND=0.5, SUPPORTED=0."""
    if not labels:
        return 0.0
    weights = {CONTRADICTED: 1.0, NOT_FOUND: 0.5, SUPPORTED: 0.0}
    return sum(weights[l] for l in labels) / len(labels)


def risk_level(score: float) -> str:
    """LOW below 0.30, MEDIUM 0.30-0.60 (inclusive), HIGH above 0.60."""
    if score < 0.30:
        return "LOW"
    if score <= 0.60:
        return "MEDIUM"
    return "HIGH"


# ---------------------------------------------------------------------------
# Model-backed checker
# ---------------------------------------------------------------------------
class Checker:
    def __init__(self):
        # Imported here so that pure-logic tests do not need torch installed.
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        self.nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
        self.nli.eval()

        # Read label order from the model config - never hardcode it.
        id2label = {int(i): str(l).lower() for i, l in self.nli.config.id2label.items()}
        label2id = {l: i for i, l in id2label.items()}
        missing = [k for k in ("entailment", "contradiction") if k not in label2id]
        if missing:
            raise RuntimeError(
                f"NLI model labels {id2label} do not include {missing}; cannot continue."
            )
        self.entail_idx = label2id["entailment"]
        self.contra_idx = label2id["contradiction"]

    def check(self, reference: str, answer: str) -> dict:
        ref_sents = split_sentences(reference)
        claims = split_sentences(answer)
        if not ref_sents:
            raise ValueError("Reference text has no sentences.")
        if not claims:
            raise ValueError("Answer has no sentences.")

        ref_emb = self.embedder.encode(ref_sents, convert_to_tensor=True, normalize_embeddings=True)
        claim_emb = self.embedder.encode(claims, convert_to_tensor=True, normalize_embeddings=True)
        sims = claim_emb @ ref_emb.T  # cosine similarity (embeddings are normalised)

        results = []
        for ci, claim in enumerate(claims):
            k = min(TOP_K, len(ref_sents))
            top_idx = self.torch.topk(sims[ci], k=k).indices.tolist()
            evidence = [ref_sents[i] for i in top_idx]

            enc = self.tokenizer(
                evidence, [claim] * len(evidence),
                padding=True, truncation=True, return_tensors="pt",
            )
            with self.torch.no_grad():
                probs = self.torch.softmax(self.nli(**enc).logits, dim=-1)
            ent = probs[:, self.entail_idx].tolist()
            con = probs[:, self.contra_idx].tolist()

            max_ent, max_con = max(ent), max(con)
            label = decide_label(max_ent, max_con)
            # Show the evidence sentence that drove the decision.
            if label == CONTRADICTED:
                best = con.index(max_con)
            else:
                best = ent.index(max_ent)
            results.append({
                "text": claim,
                "label": label,
                "entailment": round(max_ent, 4),
                "contradiction": round(max_con, 4),
                "best_evidence": evidence[best],
            })

        score = risk_score([r["label"] for r in results])
        return {"risk_level": risk_level(score), "risk_score": round(score, 4), "claims": results}


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
state = {"checker": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["checker"] = Checker()
    except Exception as e:  # never fake results: remember the error and report it
        state["checker"] = None
        state["error"] = f"{type(e).__name__}: {e}"
        print(f"[VeriGuard] MODEL LOAD FAILED: {state['error']}")
    yield


app = FastAPI(title="VeriGuard AI", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CheckRequest(BaseModel):
    reference: str
    answer: str


@app.get("/health")
def health():
    return {
        "status": "ok" if state["checker"] else "models_not_loaded",
        "models_loaded": state["checker"] is not None,
        "error": state["error"],
    }


@app.get("/samples")
def samples():
    path = DATA_DIR / "sample_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/check")
def check(req: CheckRequest):
    if state["checker"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Models are not loaded, so no check was run. Reason: {state['error']}",
        )
    try:
        return state["checker"].check(req.reference, req.answer)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
