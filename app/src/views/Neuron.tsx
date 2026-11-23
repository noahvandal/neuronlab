import { Fragment, useEffect, useState } from "react";
import { api, type NeuronInfo } from "../api";
import { useStore } from "../store";

export function heat(a: number, max: number): string {
  const t = Math.max(-1, Math.min(1, a / (max || 1)));
  const pct = (Math.abs(t) * 60).toFixed(1);
  return `color-mix(in srgb, var(${t >= 0 ? "--pos" : "--neg"}) ${pct}%, transparent)`;
}

export default function Neuron() {
  const { neuronFocus, inspect, sendToSteer, status } = useStore();
  const [layer, setLayer] = useState(neuronFocus?.layer ?? 14);
  const [neuron, setNeuron] = useState(neuronFocus?.neuron ?? 8949);
  const [info, setInfo] = useState<NeuronInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (neuronFocus) {
      setLayer(neuronFocus.layer);
      setNeuron(neuronFocus.neuron);
    }
  }, [neuronFocus]);

  useEffect(() => {
    if (!status || status.loading) return;
    let current = true;
    setLoading(true);
    setError(null);
    // Weights and stats come back instantly; example contexts need a forward pass, so they follow.
    api
      .neuron(layer, neuron, false)
      .then((quick) => current && setInfo(quick))
      .then(() => (status.catalog ? api.neuron(layer, neuron, true) : null))
      .then((full) => current && full && setInfo(full))
      .catch((e) => current && setError(e.message))
      .finally(() => current && setLoading(false));
    return () => {
      current = false;
    };
  }, [layer, neuron, status?.loading, status?.catalog?.created]);

  const maxAbs = info?.corpora ? Math.max(...info.corpora.map((c) => Math.abs(c.mean_abs)), 1e-6) : 1;

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="view-head">
        <div>
          <h1>
            Neuron <span className="mono">L{layer} N{neuron}</span>
          </h1>
          <p>What one neuron reads (the contexts it fires on) and what it writes (the tokens its output direction promotes).</p>
        </div>
        <div className="row">
          <span className="muted">L</span>
          <input type="number" min={0} max={(status?.n_layers ?? 32) - 1} value={layer} onChange={(e) => inspect(+e.target.value, neuron)} />
          <span className="muted">N</span>
          <input type="number" min={0} max={(status?.d_mlp ?? 9216) - 1} value={neuron} onChange={(e) => inspect(layer, +e.target.value)} />
          <button className="btn primary" onClick={() => sendToSteer(`L${layer} N${neuron}`, [{ layer, neuron, dose: 1 }])}>
            Steer →
          </button>
        </div>
      </div>
      {error && <div className="error">{error}</div>}
      {loading && !info && <div className="muted">Loading…</div>}
      {info && (
        <>
          <div className="split">
            <div className="panel col">
              <h3>Writes (logit lens of its W_down column)</h3>
              <div className="split">
                <div className="col" style={{ gap: 3 }}>
                  <span className="small" style={{ color: "var(--pos)" }}>promotes</span>
                  {info.lens.promote.map(([t, v], i) => (
                    <span key={i} className="mono small">
                      {JSON.stringify(t)} <span className="faint">{v.toFixed(2)}</span>
                    </span>
                  ))}
                </div>
                <div className="col" style={{ gap: 3 }}>
                  <span className="small" style={{ color: "var(--neg)" }}>suppresses</span>
                  {info.lens.suppress.map(([t, v], i) => (
                    <span key={i} className="mono small">
                      {JSON.stringify(t)} <span className="faint">{v.toFixed(2)}</span>
                    </span>
                  ))}
                </div>
              </div>
            </div>
            <div className="panel col">
              <h3>Numbers</h3>
              <dl className="kv">
                <dt>‖W_down column‖</dt>
                <dd>{info.colnorm.toFixed(4)}</dd>
                <dt>activation delta at dose 1</dt>
                <dd>{info.delta_per_dose.toFixed(2)}</dd>
                {info.atlas && (
                  <>
                    <dt>atlas cluster</dt>
                    <dd>{info.atlas.cluster < 0 ? "unclustered" : `#${info.atlas.cluster}`}</dd>
                  </>
                )}
                {Object.entries(info.screens).map(([p, s]) => (
                  <Fragment key={p}>
                    <dt>{p} screen</dt>
                    <dd>
                      score {s.score.toFixed(3)} · effect {s.effect.toFixed(2)} · align {s.align.toFixed(3)}
                    </dd>
                  </Fragment>
                ))}
              </dl>
              {info.corpora && (
                <>
                  <h3 style={{ marginTop: 8 }}>Mean |activation| by corpus</h3>
                  {info.corpora.map((c) => (
                    <div key={c.corpus} className="row small">
                      <span style={{ width: 70 }} className="muted">
                        {c.corpus}
                      </span>
                      <div style={{ width: 260, background: "var(--line)", borderRadius: 2 }}>
                        <div className="bar" style={{ width: `${(100 * c.mean_abs) / maxAbs}%` }} />
                      </div>
                      <span className="mono faint">{c.mean_abs.toFixed(3)}</span>
                    </div>
                  ))}
                </>
              )}
            </div>
          </div>
          <div className="panel" style={{ padding: 0 }}>
            <div style={{ padding: "12px 14px" }}>
              <h3>Reads (top activating contexts from the catalog)</h3>
            </div>
            {!info.examples && (
              <div className="empty" style={{ margin: 14 }}>
                {status?.catalog ? "Reading this neuron's top contexts…" : "Build the catalog (Atlas → Build catalog) to see where this neuron fires."}
              </div>
            )}
            {info.examples?.map((ex, i) => {
              const m = Math.max(...ex.acts.map(Math.abs), 1e-6);
              return (
                <div key={i} className="example">
                  <span className="tag" style={{ marginRight: 8 }}>
                    {ex.corpus} · {ex.max.toFixed(2)}
                  </span>
                  {ex.tokens.map((t, j) => (
                    <span key={j} className={"tok" + (j === ex.peak ? " peak" : "")} style={{ background: heat(ex.acts[j], m) }} title={ex.acts[j].toFixed(3)}>
                      {t}
                    </span>
                  ))}
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
