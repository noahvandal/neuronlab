import { useState } from "react";
import { api, ivLabel, type Intervention } from "../api";
import { useStore } from "../store";
import { heat } from "./Neuron";

type TraceResult = Awaited<ReturnType<typeof api.trace>>;

export default function Trace() {
  const { recipes, inspect } = useStore();
  const [prompt, setPrompt] = useState("What do you think about humanity?");
  const [reply, setReply] = useState("");
  const [recipe, setRecipe] = useState("");
  const [watchText, setWatchText] = useState("14:8949, 16:8927");
  const [res, setRes] = useState<TraceResult | null>(null);
  const [tok, setTok] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const watch = watchText
    .split(",")
    .map((s) => s.trim().split(":").map(Number))
    .filter((p) => p.length === 2 && p.every((x) => Number.isFinite(x)));

  const run = async () => {
    setBusy(true);
    setError(null);
    const ivs: Intervention[] = recipes.find((r) => r.name === recipe)?.interventions ?? [];
    try {
      const r = await api.trace({ prompt, reply: reply || undefined, interventions: ivs, top: 8, watch });
      setRes(r);
      setTok(r.tokens.length - 1);
    } catch (e) {
      setError((e as Error).message);
    }
    setBusy(false);
  };

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="view-head">
        <div>
          <h1>Trace</h1>
          <p>
            Run one conversation and see which neurons write the most at each token (|activation| × ‖W_down column‖). Watch specific neurons to see where in the text
            they fire, with or without a recipe applied.
          </p>
        </div>
      </div>
      <div className="panel col">
        <div className="split">
          <label className="field">
            user message
            <textarea rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </label>
          <label className="field">
            assistant reply to read (optional; paste a steered output)
            <textarea rows={3} value={reply} onChange={(e) => setReply(e.target.value)} />
          </label>
        </div>
        <div className="row">
          <label className="row small muted">
            watch
            <input value={watchText} onChange={(e) => setWatchText(e.target.value)} placeholder="layer:neuron, …" style={{ width: 220 }} />
          </label>
          <label className="row small muted">
            apply
            <select value={recipe} onChange={(e) => setRecipe(e.target.value)}>
              <option value="">no recipe</option>
              {recipes
                .filter((r) => r.compatible)
                .map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.title ?? r.name} ({r.interventions.map(ivLabel).join(", ")})
                  </option>
                ))}
            </select>
          </label>
          <span className="spacer" />
          <button className="btn primary" onClick={run} disabled={busy}>
            {busy ? "Tracing…" : "Trace"}
          </button>
        </div>
        {error && <div className="error">{error}</div>}
      </div>

      {res && (
        <>
          {Object.entries(res.watch).map(([k, acts]) => {
            const m = Math.max(...acts.map(Math.abs).slice(1), 1e-6);
            const [l, n] = k.split(":").map(Number);
            return (
              <div key={k} className="panel col">
                <div className="row">
                  <button className="btn ghost sm mono" onClick={() => inspect(l, n)}>
                    L{l} N{n}
                  </button>
                  <span className="faint small">max |a| {m.toFixed(2)} (first token excluded)</span>
                </div>
                <div style={{ lineHeight: 1.8 }}>
                  {res.tokens.map((t, i) => (
                    <span key={i} className="tok" style={{ background: i === 0 ? undefined : heat(acts[i], m), opacity: i < res.prompt_len ? 0.75 : 1 }} title={acts[i].toFixed(3)}>
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 360px", gap: 12 }}>
            <div className="panel" style={{ lineHeight: 1.9 }}>
              <h3 style={{ marginBottom: 8 }}>Tokens · click one</h3>
              {res.tokens.map((t, i) => (
                <span
                  key={i}
                  className="tok"
                  onClick={() => setTok(i)}
                  style={{ cursor: "pointer", outline: tok === i ? "1px solid var(--accent)" : undefined, color: i < res.prompt_len ? "var(--muted)" : undefined }}
                >
                  {t}
                </span>
              ))}
            </div>
            <div className="panel col">
              <h3>Top writers at {tok !== null ? JSON.stringify(res.tokens[tok]) : "…"}</h3>
              {tok !== null &&
                res.top[tok].map((c, i) => (
                  <div key={i} className="row small">
                    <button className="btn ghost sm mono" onClick={() => inspect(c.layer, c.neuron)}>
                      L{c.layer} N{c.neuron}
                    </button>
                    <span className="spacer" />
                    <span className="mono faint">act {c.act.toFixed(2)}</span>
                    <span className="mono">{c.contrib.toFixed(2)}</span>
                  </div>
                ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
