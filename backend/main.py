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
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import wiki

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


def build_premise(ref_sents: List[str], top_idx: List[int]) -> str:
    """Build one evidence passage for the NLI model.

    Reference sentences often use pronouns ("He built it...", "It was released in 1991").
    Judged alone, such a sentence has no subject, so the model cannot tell what it is about.
    We therefore (1) join the retrieved evidence sentences in their ORIGINAL order, so a
    pronoun sits next to the sentence that names its subject, and (2) put the reference's
    first (topic) sentence in front when it is not already included.
    """
    if not ref_sents:
        return ""
    idx = sorted(set(top_idx))
    parts = [ref_sents[i] for i in idx]
    if 0 not in idx:
        parts.insert(0, ref_sents[0])
    return " ".join(parts)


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

    def _nli(self, premise: str, claim: str):
        """One NLI call. Returns (entailment_prob, contradiction_prob)."""
        enc = self.tokenizer(premise, claim, truncation=True, return_tensors="pt")
        with self.torch.no_grad():
            probs = self.torch.softmax(self.nli(**enc).logits, dim=-1)[0]
        return probs[self.entail_idx].item(), probs[self.contra_idx].item()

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
            joined = build_premise(ref_sents, top_idx)

            # Contradiction comes ONLY from the joined passage: a single loosely related
            # sentence read alone can look like a contradiction ("citizen in 1882" vs "born in Scotland").
            ent, con = self._nli(joined, claim)
            best_evidence = joined

            # Support: the best of (each evidence sentence alone) and (the joined passage).
            # Alone is sharper when one sentence says it all; joined fixes pronouns ("He built it...").
            for i in sorted(set(top_idx)):
                e_alone, _ = self._nli(ref_sents[i], claim)
                if e_alone > ent:
                    ent, best_evidence = e_alone, ref_sents[i]

            label = decide_label(ent, con)
            results.append({
                "text": claim,
                "label": label,
                "entailment": round(ent, 4),
                "contradiction": round(con, 4),
                "best_evidence": best_evidence,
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


class AutoCheckRequest(BaseModel):
    answer: str


@app.post("/check_auto")
def check_auto(req: AutoCheckRequest):
    """No reference needed: each claim is checked against Wikipedia text found for that claim."""
    if state["checker"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Models are not loaded, so no check was run. Reason: {state['error']}",
        )
    claims = split_sentences(req.answer)
    if not claims:
        raise HTTPException(status_code=400, detail="Answer has no sentences.")

    results = []
    for original in claims:
        # "It was designed by X." -> "The Eiffel Tower was designed by X." (subject of 1st sentence)
        claim = wiki.resolve_pronoun(original, claims[0])
        try:
            ref = wiki.fetch_reference(claim)
        except wiki.WikiError as e:
            raise HTTPException(status_code=502, detail=f"Could not reach Wikipedia: {e}")
        if not ref["text"]:
            # Nothing found for this claim: it cannot be verified.
            results.append({"text": original, "checked_as": claim, "label": NOT_FOUND,
                            "entailment": 0.0, "contradiction": 0.0, "best_evidence": "",
                            "sources": []})
            continue
        try:
            checked = state["checker"].check(ref["text"], claim)["claims"]
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        for r in checked:
            r["text"] = original
            r["checked_as"] = claim
            r["sources"] = ref["sources"]
            results.append(r)

    score = risk_score([r["label"] for r in results])
    return {"mode": "wikipedia", "risk_level": risk_level(score),
            "risk_score": round(score, 4), "claims": results}


# ---------------------------------------------------------------------------
# Optional: serve the built frontend (used in the Docker / Hugging Face deployment).
# Locally the "static" folder does not exist, so nothing changes. Must stay LAST so the
# API routes above take priority.
# ---------------------------------------------------------------------------
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
