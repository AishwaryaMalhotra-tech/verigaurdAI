import { useEffect, useState } from "react";

type Label = "SUPPORTED" | "CONTRADICTED" | "NOT FOUND";
type Risk = "LOW" | "MEDIUM" | "HIGH";
type Mode = "reference" | "wikipedia";

interface Source {
  title: string;
  url: string;
}
interface Claim {
  text: string;
  label: Label;
  entailment: number;
  contradiction: number;
  best_evidence: string;
  checked_as?: string;
  sources?: Source[];
}
interface CheckResult {
  risk_level: Risk;
  risk_score: number;
  claims: Claim[];
  mode?: string;
}
interface Sample {
  id: string;
  title: string;
  reference: string;
  correct_answer: string;
  hallucinated_answer: string;
}

const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

const LABEL_STYLE: Record<Label, string> = {
  SUPPORTED: "bg-green-100 text-green-800 border-green-300",
  CONTRADICTED: "bg-red-100 text-red-800 border-red-300",
  "NOT FOUND": "bg-amber-100 text-amber-800 border-amber-300",
};
const RISK_STYLE: Record<Risk, string> = {
  LOW: "bg-green-600",
  MEDIUM: "bg-amber-500",
  HIGH: "bg-red-600",
};

async function post<T>(path: string, body: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error(
      "Cannot reach the backend. Is it running, and has it finished loading the models?"
    );
  }
  if (!res.ok) {
    let detail = `Server error (${res.status})`;
    try {
      const j = await res.json();
      if (typeof j.detail === "string") detail = j.detail;
    } catch {
      /* keep the generic message */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export default function App() {
  const [mode, setMode] = useState<Mode>("reference");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [reference, setReference] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CheckResult | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/samples`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error("samples"))))
      .then((d) => setSamples(d.passages as Sample[]))
      .catch(() => setSamples([]));
  }, []);

  function loadSample(value: string) {
    if (!value) return;
    const [idx, kind] = value.split(":");
    const s = samples[Number(idx)];
    if (!s) return;
    setReference(s.reference);
    setAnswer(kind === "h" ? s.hallucinated_answer : s.correct_answer);
    setResult(null);
    setError(null);
  }

  function switchMode(m: Mode) {
    setMode(m);
    setResult(null);
    setError(null);
  }

  const canCheck =
    !loading && answer.trim() !== "" && (mode === "wikipedia" || reference.trim() !== "");

  async function runCheck() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data =
        mode === "wikipedia"
          ? await post<CheckResult>("/check_auto", { answer })
          : await post<CheckResult>("/check", { reference, answer });
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  const tabClass = (m: Mode) =>
    `px-4 py-2 rounded-md text-sm font-medium border ${
      mode === m
        ? "bg-blue-600 text-white border-blue-600"
        : "bg-white text-gray-700 border-gray-300 hover:bg-gray-50"
    }`;

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900">
      <div className="max-w-5xl mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold">VeriGuard AI</h1>
        <p className="mt-1 text-gray-600">
          Checks each sentence of an AI answer and labels it SUPPORTED, CONTRADICTED or NOT FOUND,
          then gives the whole answer a risk level.
        </p>

        <div className="mt-6 flex flex-wrap gap-2">
          <button className={tabClass("reference")} onClick={() => switchMode("reference")}>
            Check against my own reference
          </button>
          <button className={tabClass("wikipedia")} onClick={() => switchMode("wikipedia")}>
            Check against Wikipedia (no reference needed)
          </button>
        </div>

        {mode === "wikipedia" && (
          <p className="mt-3 text-sm text-gray-600">
            For each sentence, the app finds matching Wikipedia articles and checks the sentence
            against them. Less precise than a reference you choose; needs internet access.
          </p>
        )}

        {samples.length > 0 && (
          <div className="mt-4 flex items-center gap-3">
            <label htmlFor="sample" className="text-sm font-medium">
              Load sample
            </label>
            <select
              id="sample"
              className="border border-gray-300 rounded-md px-3 py-2 bg-white text-sm"
              defaultValue=""
              onChange={(e) => loadSample(e.target.value)}
            >
              <option value="">Choose a sample...</option>
              {samples.map((s, i) => (
                <optgroup key={s.id} label={s.title}>
                  <option value={`${i}:c`}>{s.title} - correct answer</option>
                  <option value={`${i}:h`}>{s.title} - hallucinated answer</option>
                </optgroup>
              ))}
            </select>
          </div>
        )}

        <div className={`mt-4 grid gap-4 ${mode === "reference" ? "md:grid-cols-2" : ""}`}>
          {mode === "reference" && (
            <div>
              <label className="block text-sm font-medium mb-1">Trusted reference text</label>
              <textarea
                className="w-full h-56 border border-gray-300 rounded-md p-3 text-sm bg-white"
                placeholder="Paste the trusted source text here..."
                value={reference}
                onChange={(e) => setReference(e.target.value)}
              />
            </div>
          )}
          <div>
            <label className="block text-sm font-medium mb-1">AI answer to check</label>
            <textarea
              className="w-full h-56 border border-gray-300 rounded-md p-3 text-sm bg-white"
              placeholder="Paste the AI-generated answer here..."
              value={answer}
              onChange={(e) => setAnswer(e.target.value)}
            />
          </div>
        </div>

        <button
          className="mt-4 px-5 py-2.5 rounded-md bg-blue-600 text-white font-medium disabled:bg-blue-300 disabled:cursor-not-allowed"
          disabled={!canCheck}
          onClick={runCheck}
        >
          {loading ? "Checking..." : "Check for hallucinations"}
        </button>

        {error && (
          <div className="mt-4 p-3 rounded-md border border-red-300 bg-red-50 text-red-800 text-sm">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-8">
            <div className="flex items-center gap-4">
              <span
                className={`px-4 py-1.5 rounded-full text-white font-semibold ${RISK_STYLE[result.risk_level]}`}
              >
                {result.risk_level} RISK
              </span>
              <span className="text-sm text-gray-600">
                risk score {result.risk_score.toFixed(3)} (0 = safe, 1 = all claims contradicted)
              </span>
            </div>

            <div className="mt-4 space-y-3">
              {result.claims.map((c, i) => (
                <div key={i} className="bg-white border border-gray-200 rounded-md p-4">
                  <div className="flex items-start gap-3">
                    <span
                      className={`shrink-0 px-2.5 py-0.5 rounded border text-xs font-semibold ${LABEL_STYLE[c.label]}`}
                    >
                      {c.label}
                    </span>
                    <p className="text-sm">{c.text}</p>
                  </div>
                  {c.checked_as && c.checked_as !== c.text && (
                    <p className="mt-2 text-xs text-gray-500">
                      Checked as: <em>{c.checked_as}</em>
                    </p>
                  )}
                  <p className="mt-2 text-xs text-gray-500">
                    entailment {(c.entailment * 100).toFixed(1)}% - contradiction{" "}
                    {(c.contradiction * 100).toFixed(1)}%
                  </p>
                  {c.best_evidence && (
                    <details className="mt-2 text-xs text-gray-600">
                      <summary className="cursor-pointer">Evidence used</summary>
                      <p className="mt-1">{c.best_evidence}</p>
                    </details>
                  )}
                  {c.sources && c.sources.length > 0 && (
                    <p className="mt-2 text-xs text-gray-600">
                      Sources:{" "}
                      {c.sources.map((s, j) => (
                        <span key={s.url}>
                          {j > 0 && ", "}
                          <a
                            href={s.url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-blue-600 underline"
                          >
                            {s.title}
                          </a>
                        </span>
                      ))}
                    </p>
                  )}
                  {mode === "wikipedia" && c.label === "NOT FOUND" && (
                    <p className="mt-2 text-xs text-gray-500">
                      Wikipedia text found for this sentence did not settle it. That does not mean
                      the sentence is false.
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        <p className="mt-10 text-xs text-gray-500">
          Prototype using small AI models; results can be wrong. NOT FOUND means the claim could not
          be verified from the text used, not that it is false.
        </p>
      </div>
    </div>
  );
}
