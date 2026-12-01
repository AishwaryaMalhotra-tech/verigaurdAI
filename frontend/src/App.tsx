import { useEffect, useState } from "react";

const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

type Passage = {
  id: string;
  title: string;
  reference: string;
  correct_answer: string;
  hallucinated_answer: string;
};

type Label = "SUPPORTED" | "CONTRADICTED" | "NOT FOUND";
type Risk = "LOW" | "MEDIUM" | "HIGH";

type Claim = {
  text: string;
  label: Label;
  entailment: number;
  contradiction: number;
  best_evidence: string;
};

type CheckResult = {
  risk_level: Risk;
  risk_score: number;
  claims: Claim[];
};

const RISK_STYLE: Record<Risk, { box: string; icon: string; text: string; note: string }> = {
  LOW: {
    box: "bg-green-100 border-green-500 text-green-900",
    icon: "✓",
    text: "LOW RISK",
    note: "Most claims are backed by the reference text.",
  },
  MEDIUM: {
    box: "bg-amber-100 border-amber-500 text-amber-900",
    icon: "⚠",
    text: "MEDIUM RISK",
    note: "Some claims are contradicted or could not be verified.",
  },
  HIGH: {
    box: "bg-red-100 border-red-500 text-red-900",
    icon: "✕",
    text: "HIGH RISK",
    note: "Many claims are contradicted or could not be verified.",
  },
};

const LABEL_STYLE: Record<Label, string> = {
  SUPPORTED: "bg-green-100 text-green-800 border-green-300",
  CONTRADICTED: "bg-red-100 text-red-800 border-red-300",
  "NOT FOUND": "bg-slate-200 text-slate-700 border-slate-400",
};

function pct(x: number): string {
  return `${(x * 100).toFixed(0)}%`;
}

export default function App() {
  const [passages, setPassages] = useState<Passage[]>([]);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [reference, setReference] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CheckResult | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/samples`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: { passages: Passage[] }) => setPassages(data.passages))
      .catch((e: Error) =>
        setSamplesError(
          `Could not load samples from ${API_URL} (${e.message}). Is the backend running?`,
        ),
      );
  }, []);

  function loadSample(value: string) {
    if (!value) return;
    const [id, kind] = value.split(":");
    const p = passages.find((x) => x.id === id);
    if (!p) return;
    setReference(p.reference);
    setAnswer(kind === "correct" ? p.correct_answer : p.hallucinated_answer);
    setResult(null);
    setError(null);
  }

  async function runCheck() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch(`${API_URL}/check`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reference, answer }),
      });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body && typeof body.detail === "string") detail = body.detail;
        } catch {
          /* keep default detail */
        }
        throw new Error(detail);
      }
      setResult((await res.json()) as CheckResult);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(
        msg === "Failed to fetch"
          ? `Cannot reach the backend at ${API_URL}. Start it with: uvicorn main:app --reload`
          : msg,
      );
    } finally {
      setLoading(false);
    }
  }

  const canCheck = !loading && reference.trim() !== "" && answer.trim() !== "";

  return (
    <main className="mx-auto max-w-5xl px-4 py-8">
      <header className="mb-6">
        <h1 className="text-3xl font-bold tracking-tight">VeriGuard AI</h1>
        <p className="mt-1 text-slate-600">
          Paste a trusted reference text and an AI answer. Each sentence of the answer is checked
          against the reference.
        </p>
      </header>

      <div className="mb-4 flex flex-wrap items-center gap-3">
        <label htmlFor="sample" className="text-sm font-medium">
          Load sample
        </label>
        <select
          id="sample"
          className="rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
          defaultValue=""
          onChange={(e) => loadSample(e.target.value)}
          disabled={passages.length === 0}
        >
          <option value="">{passages.length === 0 ? "(no samples loaded)" : "Choose a sample…"}</option>
          {passages.map((p) => (
            <optgroup key={p.id} label={p.title}>
              <option value={`${p.id}:correct`}>{p.title} – correct answer</option>
              <option value={`${p.id}:hallucinated`}>{p.title} – hallucinated answer</option>
            </optgroup>
          ))}
        </select>
        {samplesError && (
          <span role="alert" className="text-sm text-red-700">
            {samplesError}
          </span>
        )}
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <label htmlFor="reference" className="mb-1 block text-sm font-medium">
            Trusted reference text
          </label>
          <textarea
            id="reference"
            className="h-52 w-full rounded-md border border-slate-300 bg-white p-3 text-sm"
            value={reference}
            onChange={(e) => setReference(e.target.value)}
            placeholder="Paste the trusted source text here…"
          />
        </div>
        <div>
          <label htmlFor="answer" className="mb-1 block text-sm font-medium">
            AI answer to check
          </label>
          <textarea
            id="answer"
            className="h-52 w-full rounded-md border border-slate-300 bg-white p-3 text-sm"
            value={answer}
            onChange={(e) => setAnswer(e.target.value)}
            placeholder="Paste the AI-generated answer here…"
          />
        </div>
      </div>

      <button
        type="button"
        onClick={runCheck}
        disabled={!canCheck}
        className="mt-4 rounded-md bg-slate-900 px-5 py-2.5 font-medium text-white hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-400"
      >
        {loading ? "Checking…" : "Check for hallucinations"}
      </button>

      {loading && (
        <p role="status" className="mt-4 text-slate-600">
          Running the models. The first check can take a few seconds…
        </p>
      )}

      {error && (
        <div role="alert" className="mt-4 rounded-md border border-red-300 bg-red-50 p-4 text-red-800">
          <strong className="block">Something went wrong</strong>
          <span className="text-sm">{error}</span>
        </div>
      )}

      {result && (
        <section className="mt-8" aria-live="polite">
          <div
            className={`flex items-center gap-4 rounded-xl border-2 p-5 ${RISK_STYLE[result.risk_level].box}`}
          >
            <span className="text-5xl leading-none" aria-hidden="true">
              {RISK_STYLE[result.risk_level].icon}
            </span>
            <div>
              <div className="text-3xl font-extrabold">{RISK_STYLE[result.risk_level].text}</div>
              <div className="text-sm">
                Risk score {result.risk_score.toFixed(2)} · {RISK_STYLE[result.risk_level].note}
              </div>
            </div>
          </div>

          <ul className="mt-6 space-y-3">
            {result.claims.map((c, i) => (
              <li key={i} className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <p className="font-medium">{c.text}</p>
                  <span
                    className={`shrink-0 rounded-full border px-3 py-0.5 text-xs font-semibold ${LABEL_STYLE[c.label]}`}
                  >
                    {c.label}
                  </span>
                </div>
                <p className="mt-2 text-sm text-slate-600">
                  <span className="font-semibold">Evidence: </span>
                  {c.best_evidence}
                </p>
                <p className="mt-2 text-xs text-slate-500">
                  Entailment {pct(c.entailment)} · Contradiction {pct(c.contradiction)}
                </p>
              </li>
            ))}
          </ul>
        </section>
      )}
    </main>
  );
}
