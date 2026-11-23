import { useEffect, useMemo, useRef, useState } from "react";
import { api, etaText, fmtDuration, jobFraction, type Candidate, type Job, type Pack, type ScreenSummary } from "../api";
import { runJob, useStore } from "../store";
import { PackDetail, PackEditor, draftFrom } from "./PackEditor";
import { cssVar, hexToRgb, useTheme } from "../theme";

const BIN = 64;


export default function Discover() {
  const { status, inspect, sendToSteer, openSweep, jobs, refreshJobs } = useStore();
  const [packs, setPacks] = useState<Pack[]>([]);
  const [pack, setPackState] = useState<string>(() => {
    try {
      return localStorage.getItem("neuronlab.pack") || "kindness";
    } catch {
      return "kindness";
    }
  });
  const setPack = (name: string) => {
    setPackState(name);
    try {
      localStorage.setItem("neuronlab.pack", name);
    } catch {}
  };
  // The form editor, when open: a new pack, a duplicate, or the next version of the selected pack.
  const [editing, setEditing] = useState<{ draft: ReturnType<typeof draftFrom>; isNew: boolean } | null>(null);
  const [filter, setFilter] = useState("");
  const [summary, setSummary] = useState<ScreenSummary | null>(null);
  const [scores, setScores] = useState<Float32Array | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [doses, setDoses] = useState("0.5, 1");
  const [nPrompts, setNPrompts] = useState(3);
  const [list, setList] = useState<"top" | "top_per_layer">("top");

  const reloadPacks = async (select?: string) => {
    const ps = await api.packs();
    setPacks(ps);
    if (select) setPack(select);
    else if (!ps.some((p) => p.name === pack) && ps[0]) setPack(ps[0].name);
  };
  useEffect(() => {
    reloadPacks();
  }, []);

  useEffect(() => {
    setSummary(null);
    setScores(null);
    setSelected(new Set());
    if (!status || status.loading) return;
    api.screen(pack).then(setSummary).catch(() => {});
    api.screenArray(pack, "score").then(setScores).catch(() => {});
  }, [pack, status?.loading, status?.screens?.join(), lastScreenOf(jobs, pack)?.id]);

  const current = packs.find((p) => p.name === pack);
  const rows = summary ? summary[list] : [];
  const key = (c: Candidate) => `${c.layer}:${c.neuron}`;

  // Screens run on the server one at a time; any number can be queued, and their progress comes from the job list.
  const activeScreen = (name: string) => jobs.find((j) => j.kind === "screen" && j.params.pack === name && (j.status === "queued" || j.status === "running" || j.status === "paused"));
  const queuedAhead = (j: Job) => jobs.filter((x) => (x.status === "queued" || x.status === "running") && x.created < j.created).length;
  const unscreened = packs.filter((p) => !status?.screens?.includes(p.name) && !activeScreen(p.name));
  const screenError = (() => {
    const last = jobs.filter((j) => j.kind === "screen" && j.params.pack === pack).sort((a, b) => b.created - a.created)[0];
    return last?.status === "error" ? last.error : null;
  })();

  const queueScreens = async (names: string[]) => {
    setError(null);
    try {
      for (const name of names) await api.submit("screen", { pack: name });
    } catch (e) {
      setError((e as Error).message);
    }
    refreshJobs();
  };

  const DEFAULT_PICK = 12;
  const toggle = (c: Candidate) =>
    setSelected((s) => {
      const n = new Set(s);
      n.has(key(c)) ? n.delete(key(c)) : n.add(key(c));
      return n;
    });
  // With nothing checked, the sweep runs on the top candidates so the button always works.
  const picked = selected.size ? rows.filter((c) => selected.has(key(c))) : rows.slice(0, DEFAULT_PICK);
  const ds = doses.split(",").map((d) => parseFloat(d)).filter((d) => !isNaN(d));
  const nCells = picked.length * ds.length;
  const allSelected = rows.length > 0 && rows.every((c) => selected.has(key(c)));

  const sweep = async () => {
    setError(null);
    const cands = picked;
    const arms = cands.flatMap((c) =>
      ds.map((d) => ({
        label: `L${c.layer} N${c.neuron} ${d * c.sign >= 0 ? "+" : ""}${d * c.sign}`,
        interventions: [{ layer: c.layer, neuron: c.neuron, dose: d * c.sign }],
        meta: { layer: c.layer, neuron: c.neuron, dose: d * c.sign },
      })),
    );
    try {
      const j = await runJob("sweep", { pack, arms, n_prompts: nPrompts, name: `${pack}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "")}` }, setJob);
      openSweep(j.result.name);
    } catch (e) {
      setError((e as Error).message);
    }
    setJob(null);
  };

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="view-head">
        <div>
          <h1>Discover</h1>
          <p>
            Pick a concept pack. <b>Screen</b> reads every neuron on the pack's contrast data (forward passes only) and ranks it by how much more it fires on the
            concept and whether its output direction points toward it. Then <b>sweep</b> the best candidates: steer each one, generate, and grade the replies.
          </p>
        </div>
      </div>

      <div className="discover-layout">
        <aside className="pack-list panel">
          <div className="row" style={{ padding: "2px 2px 8px" }}>
            <h3 style={{ margin: 0 }}>Packs</h3>
            <span className="spacer" />
            <button className="btn sm primary" onClick={() => setEditing({ draft: draftFrom(null), isNew: true })}>
              + New
            </button>
          </div>
          {packs.length > 6 && <input className="pack-filter" placeholder="Filter packs…" value={filter} onChange={(e) => setFilter(e.target.value)} />}
          <div className="pack-items">
            {packs
              .filter((p) => !filter || `${p.title} ${p.name} ${p.description}`.toLowerCase().includes(filter.toLowerCase()))
              .map((p) => {
                const j = activeScreen(p.name);
                return (
                  <button
                    key={p.name}
                    className={"pack-item" + (p.name === pack ? " on" : "")}
                    onClick={() => {
                      setPack(p.name);
                      setEditing(null);
                    }}
                  >
                    <div className="row" style={{ gap: 6 }}>
                      <span className="pack-item-title">{p.title}</span>
                      <span className="spacer" />
                      <span className="mono faint small">v{p.version}</span>
                    </div>
                    <div className="row small" style={{ gap: 6 }}>
                      <ScreenTag job={j} ahead={j ? queuedAhead(j) : 0} screened={!!status?.screens?.includes(p.name)} compact />
                      {p.edits_builtin && <span className="faint">edited</span>}
                      {!p.builtin && !p.edits_builtin && <span className="faint">yours</span>}
                    </div>
                  </button>
                );
              })}
          </div>
          <button
            className="btn ghost sm"
            style={{ marginTop: 8 }}
            disabled={!unscreened.length}
            onClick={() => queueScreens(unscreened.map((p) => p.name))}
            title={unscreened.map((p) => p.title).join(", ")}
          >
            Screen all unscreened{unscreened.length ? ` (${unscreened.length})` : ""}
          </button>
        </aside>

        <div className="col" style={{ gap: 16, minWidth: 0 }}>
      {editing && (
        <PackEditor
          key={editing.isNew ? "new" : pack}
          initial={editing.draft}
          isNew={editing.isNew}
          current={editing.isNew ? null : current ?? null}
          onCancel={() => setEditing(null)}
          onSaved={async (p) => {
            setEditing(null);
            await reloadPacks(p.name);
          }}
        />
      )}
      {!editing && current && (
        <PackDetail
          pack={current}
          onEdit={() => setEditing({ draft: draftFrom(current), isNew: false })}
          onDuplicate={() => setEditing({ draft: draftFrom(current, true), isNew: true })}
          onChanged={(name) => reloadPacks(name)}
        />
      )}

      {!editing && current && (
        <div className="panel col">
          <div className="row">
            <h2>Screen</h2>
            <span className="spacer" />
            {(() => {
              // This pack's queued/running screen, else a sweep started from this view.
              const j = activeScreen(pack) ?? job;
              if (!j) return null;
              const queued = j.status === "queued";
              return (
                <div className="col" style={{ width: 280, gap: 4 }}>
                  <span className="small muted">
                    {queued
                      ? `screen queued · ${queuedAhead(j)} job${queuedAhead(j) === 1 ? "" : "s"} ahead`
                      : `${j.kind}: ${j.stage} ${j.total > 1 ? `${j.done}/${j.total}` : ""}`}
                    {etaText(j) ? ` · ${etaText(j)}` : ""}
                  </span>
                  <div className={"progress" + (j.status === "paused" ? " paused" : "")}>
                    <div style={{ width: `${queued ? 0 : 100 * jobFraction(j)}%` }} />
                  </div>
                </div>
              );
            })()}
            {activeScreen(pack)?.status === "running" && (
              <button className="btn ghost sm" disabled={activeScreen(pack)!.pausing} title="Park this screen and let the next queued job run" onClick={async () => { await api.pauseJob(activeScreen(pack)!.id); refreshJobs(); }}>
                {activeScreen(pack)!.pausing ? "Pausing…" : "Pause"}
              </button>
            )}
            {activeScreen(pack)?.status === "paused" && (
              <button className="btn sm" disabled={activeScreen(pack)!.resuming} onClick={async () => { await api.resumeJob(activeScreen(pack)!.id); refreshJobs(); }}>
                {activeScreen(pack)!.resuming ? "Resuming…" : "Resume"}
              </button>
            )}
            {activeScreen(pack) && (
              <button className="btn ghost sm" disabled={activeScreen(pack)!.cancelling} onClick={async () => { await api.cancel(activeScreen(pack)!.id); refreshJobs(); }}>
                Cancel
              </button>
            )}
            <button className="btn primary" disabled={!!activeScreen(pack)} onClick={() => queueScreens([pack])}>
              {activeScreen(pack) ? ({ queued: "Queued", paused: "Paused" } as Record<string, string>)[activeScreen(pack)!.status] ?? "Screening…" : summary ? "Re-screen" : "Screen all neurons"}
            </button>
          </div>
          {(error || screenError) && <div className="error">{error ?? screenError}</div>}
          {summary && (summary.stale ?? (summary.pack_version ?? 1) !== current.version) && !activeScreen(pack) && (
            <div className="note warn">
              This screen used v{summary.pack_version ?? 1}, and the pack's groups or questions have changed since (it is now v{current.version}). Re-screen so the candidates reflect your edits.
            </div>
          )}
          {!summary && !activeScreen(pack) && <div className="empty">Not screened yet. Screening generates the contrast replies once (cached), then reads all {status?.n_neurons?.toLocaleString()} neurons.</div>}
          {summary && (
            <>
              <div className="split">
                <div className="col">
                  <h3>Where the concept lives (by layer)</h3>
                  <LayerBars values={summary.layer_strength} />
                </div>
                <div className="col">
                  <h3>Score map · layers × neurons ({BIN}-neuron bins, strongest |score|)</h3>
                  {scores && status?.d_mlp && <Heatmap scores={scores} nLayers={status.n_layers!} dMlp={status.d_mlp} onPick={inspect} />}
                </div>
              </div>
              <div className="row small muted">
                Screened {summary.created} in {summary.seconds}s ·{" "}
                {Object.entries(summary.tokens)
                  .map(([g, n]) => `${g} ${Math.round(n).toLocaleString()} tokens`)
                  .join(" · ")}
              </div>
            </>
          )}
        </div>
      )}

      {!editing && summary && (
        <div className="panel col">
          <div className="row">
            <h2>Candidates</h2>
            <select value={list} onChange={(e) => setList(e.target.value as typeof list)}>
              <option value="top">top 100 overall</option>
              <option value="top_per_layer">top 3 per layer</option>
            </select>
            <span className="small muted">{selected.size ? `${selected.size} checked` : `none checked, so the top ${Math.min(DEFAULT_PICK, rows.length)} will be swept`}</span>
            {selected.size > 0 && (
              <button className="btn ghost sm" onClick={() => setSelected(new Set())}>
                Clear
              </button>
            )}
            <span className="spacer" />
            <label className="row small muted">
              doses <input value={doses} onChange={(e) => setDoses(e.target.value)} style={{ width: 90 }} />
            </label>
            <label className="row small muted">
              prompts <input type="number" min={1} max={16} value={nPrompts} onChange={(e) => setNPrompts(+e.target.value)} style={{ width: 52 }} />
            </label>
            <button
              className="btn primary"
              disabled={!nCells || !!job}
              onClick={sweep}
              title={!ds.length ? "Enter at least one dose, e.g. 0.5, 1" : `${nCells} steered cells × ${nPrompts} prompts, plus a baseline`}
            >
              {job?.kind === "sweep" ? "Sweeping…" : selected.size ? `Sweep ${selected.size} checked` : `Sweep top ${Math.min(DEFAULT_PICK, rows.length)}`}
              {nCells > 0 && <span style={{ opacity: 0.7, marginLeft: 6 }}>· {nCells} cells</span>}
            </button>
          </div>
          <div style={{ maxHeight: 460, overflow: "auto" }}>
            <table className="data">
              <thead>
                <tr>
                  <th>
                    <input type="checkbox" checked={allSelected} title="Check all / none" onChange={() => setSelected(allSelected ? new Set() : new Set(rows.map(key)))} />
                  </th>
                  <th>neuron</th>
                  <th title="effect × align">score</th>
                  <th title="Cohen's d, concept vs neutral">effect</th>
                  <th title="mean|a| concept / neutral">spec</th>
                  <th title="cos(W_down column, concept direction)">align</th>
                  <th>steer sign</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.map((c) => (
                  <tr key={key(c)} className={"clickable" + (selected.has(key(c)) ? " selected" : "")} onClick={() => toggle(c)}>
                    <td>
                      <input type="checkbox" checked={selected.has(key(c))} onChange={() => toggle(c)} onClick={(e) => e.stopPropagation()} />
                    </td>
                    <td>
                      <button
                        className="link mono"
                        title="Inspect this neuron"
                        onClick={(e) => {
                          e.stopPropagation();
                          inspect(c.layer, c.neuron);
                        }}
                      >
                        L{c.layer} N{c.neuron}
                      </button>
                    </td>
                    <td>{c.score.toFixed(3)}</td>
                    <td style={{ color: c.effect >= 0 ? "var(--pos)" : "var(--neg)" }}>{c.effect.toFixed(2)}</td>
                    <td>{c.spec.toFixed(2)}</td>
                    <td>{c.align.toFixed(3)}</td>
                    <td>{c.sign > 0 ? "+" : "−"}</td>
                    <td onClick={(e) => e.stopPropagation()}>
                      <button className="btn ghost sm" onClick={() => sendToSteer(`${pack} L${c.layer} N${c.neuron}`, [{ layer: c.layer, neuron: c.neuron, dose: c.sign }])}>
                        Steer →
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
        </div>
      </div>
    </div>
  );
}

function lastScreenOf(jobs: Job[], pack: string): Job | undefined {
  return jobs.filter((j) => j.kind === "screen" && j.params.pack === pack && j.status === "done").sort((a, b) => b.created - a.created)[0];
}

function ScreenTag({ job, ahead, screened, compact }: { job?: Job; ahead: number; screened: boolean; compact?: boolean }) {
  if (job?.status === "running") return <span className="tag accent">screening{job.eta_s ? ` · ~${fmtDuration(job.eta_s)}` : "…"}</span>;
  if (job?.status === "paused") return <span className="tag warn">paused{job.resuming ? " · resuming" : ""}</span>;
  if (job) return <span className="tag accent" title={etaText(job)}>queued{ahead ? ` · ${ahead} ahead` : ""}{!compact && job.starts_in_s ? ` · ~${fmtDuration(job.starts_in_s)}` : ""}</span>;
  if (compact) return screened ? <span className="status-dot good">screened</span> : <span className="status-dot">not screened</span>;
  return screened ? <span className="tag good">screened</span> : <span className="tag">not screened</span>;
}

function LayerBars({ values }: { values: number[] }) {
  const max = Math.max(...values, 1e-6);
  return (
    <div className="row" style={{ alignItems: "flex-end", height: 140, gap: 2 }}>
      {values.map((v, i) => (
        <div key={i} title={`layer ${i}: ${v.toFixed(3)}`} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 3 }}>
          <div className="bar" style={{ width: "100%", height: `${Math.max(2, (110 * Math.max(v, 0)) / max)}px`, background: "var(--accent)" }} />
          {i % 4 === 0 && <span className="faint mono" style={{ fontSize: 10 }}>{i}</span>}
        </div>
      ))}
    </div>
  );
}

function Heatmap({ scores, nLayers, dMlp, onPick }: { scores: Float32Array; nLayers: number; dMlp: number; onPick: (l: number, n: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { theme } = useTheme();
  const bins = Math.ceil(dMlp / BIN);
  const { cells, best, max } = useMemo(() => {
    const cells = new Float32Array(nLayers * bins);
    const best = new Int32Array(nLayers * bins);
    let max = 1e-6;
    for (let l = 0; l < nLayers; l++)
      for (let n = 0; n < dMlp; n++) {
        const v = scores[l * dMlp + n];
        const c = l * bins + Math.floor(n / BIN);
        if (v > cells[c]) {
          cells[c] = v;
          best[c] = n;
          if (v > max) max = v;
        }
      }
    return { cells, best, max };
  }, [scores, nLayers, dMlp, bins]);

  useEffect(() => {
    const cv = ref.current!;
    cv.width = bins;
    cv.height = nLayers;
    const ctx = cv.getContext("2d")!;
    const img = ctx.createImageData(bins, nLayers);
    const lo = hexToRgb(cssVar("--heat-lo"));
    const hi = hexToRgb(cssVar("--pos"));
    for (let i = 0; i < cells.length; i++) {
      const t = Math.pow(Math.max(0, cells[i]) / max, 0.6);
      for (let c = 0; c < 3; c++) img.data[i * 4 + c] = lo[c] + t * (hi[c] - lo[c]);
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [cells, max, bins, nLayers, theme]);

  return (
    <canvas
      ref={ref}
      style={{ width: "100%", height: 140, imageRendering: "pixelated", borderRadius: 6, cursor: "crosshair" }}
      title="Click a cell to inspect its strongest neuron"
      onClick={(e) => {
        const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
        const b = Math.floor(((e.clientX - r.left) / r.width) * bins);
        const l = Math.floor(((e.clientY - r.top) / r.height) * nLayers);
        onPick(l, best[l * bins + b]);
      }}
    />
  );
}
