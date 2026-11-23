import { useStore, type View } from "./store";
import { useTheme, type ThemePref } from "./theme";
import { useEffect, useState } from "react";
import { api, etaText, jobFraction, type ModelChoice, type Status } from "./api";
import Steer from "./views/Steer";
import Recipes from "./views/Recipes";
import Discover from "./views/Discover";
import Sweeps from "./views/Sweeps";
import Bench from "./views/Bench";
import Neuron from "./views/Neuron";
import Atlas from "./views/Atlas";
import Trace from "./views/Trace";
import Jobs from "./views/Jobs";
import Agents from "./views/Agents";

const NAV: { id: View; label: string; soon?: boolean }[] = [
  { id: "steer", label: "Steer" },
  { id: "recipes", label: "Recipes" },
  { id: "discover", label: "Discover" },
  { id: "sweeps", label: "Sweeps" },
  { id: "bench", label: "Benchmarks" },
  { id: "atlas", label: "Atlas" },
  { id: "neuron", label: "Neuron" },
  { id: "trace", label: "Trace" },
  { id: "jobs", label: "Jobs" },
  { id: "agents", label: "Agents" },
];

export default function App() {
  const { view, go, status, jobs } = useStore();
  const { pref, setPref } = useTheme();
  const running = jobs.filter((j) => j.status === "running" || j.status === "queued");
  const active = jobs.find((j) => j.status === "running");
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-dot" /> neuronlab
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <button key={n.id} className={view === n.id ? "active" : ""} onClick={() => go(n.id)}>
              <span>{n.label}</span>
              {n.soon && <span className="soon">soon</span>}
              {n.id === "jobs" && running.length > 0 && <span className="tag accent">{running.length}</span>}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          {status === null && <span className="faint">connecting to server…</span>}
          {status && <ModelPicker status={status} />}
          {status?.loading && <span>{status.switching_to ? `switching to ${status.switching_to.split("/").pop()}… (downloads it the first time)` : "loading model…"}</span>}
          {status?.error && <span className="error">{status.error}</span>}
          {status && !status.loading && !status.error && (
            <div className="col" style={{ gap: 2 }}>
              <span className="faint mono">
                {status.n_layers} layers × {status.d_mlp?.toLocaleString()}
              </span>
              <span className="faint mono">{status.n_neurons?.toLocaleString()} neurons</span>
            </div>
          )}
        </div>
      </aside>
      <main className="main">
        <div className="topbar">
          <span className="muted">{NAV.find((n) => n.id === view)?.label}</span>
          <div className="spacer" />
          {active && (
            <button className="btn ghost sm" onClick={() => go("jobs")}>
              {active.kind}: {active.stage} · {Math.round(100 * jobFraction(active))}%
              {etaText(active) ? ` · ${etaText(active)}` : ""}
            </button>
          )}
          <div className="seg" role="radiogroup" aria-label="Theme">
            {(["system", "light", "dark"] as ThemePref[]).map((p) => (
              <button key={p} className={pref === p ? "on" : ""} role="radio" aria-checked={pref === p} onClick={() => setPref(p)}>
                {p === "system" ? "Auto" : p === "light" ? "Light" : "Dark"}
              </button>
            ))}
          </div>
        </div>
        <div className="view" style={view === "steer" ? { overflow: "hidden" } : undefined}>
          {view === "steer" && <Steer />}
          {view === "recipes" && <Recipes />}
          {view === "discover" && <Discover />}
          {view === "sweeps" && <Sweeps />}
          {view === "bench" && <Bench />}
          {view === "neuron" && <Neuron />}
          {view === "atlas" && <Atlas />}
          {view === "trace" && <Trace />}
          {view === "jobs" && <Jobs />}
          {view === "agents" && <Agents />}
        </div>
      </main>
    </div>
  );
}

// The loaded checkpoint, switchable between the offered quantizations. One model is in memory at a time; each keeps
// its own screens, sweeps and catalogs, and every run records which one produced it.
function ModelPicker({ status }: { status: Status }) {
  const [choices, setChoices] = useState<ModelChoice[]>([]);
  useEffect(() => {
    api.models().then(setChoices).catch(() => {});
  }, [status.model_id, status.loading]);
  if (!choices.length) return <span style={{ color: "var(--text)" }}>{status.model_id.split("/").pop()}</span>;
  const pick = async (id: string) => {
    const c = choices.find((x) => x.id === id)!;
    const note = c.downloaded ? "" : ` It downloads first (${c.size_gb} GB).`;
    if (!window.confirm(`Switch to ${c.label}? The current model is unloaded.${note} Screens, sweeps and catalogs are kept per model.`)) return;
    try {
      await api.setModel(id);
    } catch (e) {
      alert((e as Error).message);
    }
  };
  return (
    <select
      className="model-picker"
      value={status.switching_to ?? status.model_id}
      disabled={status.loading}
      onChange={(e) => pick(e.target.value)}
      title="Model in use; every run records which model made it"
    >
      {choices.map((c) => (
        <option key={c.id} value={c.id}>
          {c.label}
          {c.downloaded ? "" : ` · download ${c.size_gb} GB`}
        </option>
      ))}
    </select>
  );
}
