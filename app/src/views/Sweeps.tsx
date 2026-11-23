import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { WS, api, ivLabel, type Intervention, type Sweep, type SweepCell } from "../api";
import { askName, slugify } from "../components/AskName";
import HelpTip from "../components/HelpTip";
import { runJob, useStore } from "../store";

export default function Sweeps() {
  const { sweepFocus, openSweep, sendToSteer, reloadRecipes, recipes, status } = useStore();
  const [list, setList] = useState<Awaited<ReturnType<typeof api.sweeps>>>([]);
  const [sweep, setSweep] = useState<Sweep | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [metric, setMetric] = useState<Metric>("score");
  const [savedColW, setColW] = useState<number[]>(loadColW);
  // A width list of the wrong length (an older layout, or state kept across a hot reload) would misalign every column.
  const colW = savedColW.length === COL_DEFAULT.length ? savedColW : COL_DEFAULT;
  useEffect(() => {
    try {
      localStorage.setItem(COL_KEY, JSON.stringify(colW));
    } catch {}
  }, [colW]);

  // Drag column `i`'s right edge to resize just that column; the table grows or shrinks (and scrolls sideways when it
  // is wider than the panel), so no other column moves.
  const dragBorder = (e: React.PointerEvent, i: number) => {
    e.preventDefault();
    e.stopPropagation();
    const el = e.currentTarget as HTMLElement;
    try {
      el.setPointerCapture(e.pointerId);
    } catch {}
    const x0 = e.clientX;
    const start = colW;
    const move = (ev: PointerEvent) => {
      const w = [...start];
      w[i] = Math.max(COL_MIN[i], Math.round(start[i] + ev.clientX - x0));
      setColW(w);
    };
    const up = () => {
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
  };

  useEffect(() => {
    if (status && !status.loading) api.sweeps().then(setList).catch(() => {});
  }, [status?.loading, sweepFocus]);

  useEffect(() => {
    const name = sweepFocus ?? list[0]?.name;
    if (name) api.sweep(name).then(setSweep).catch(() => setSweep(null));
  }, [sweepFocus, list]);

  const base = sweep?.cells[0];
  const cells = sweep ? [...sweep.cells.slice(1)].sort((a, b) => metricOf(b, metric) - metricOf(a, metric)) : [];
  // Table order: a clicked column header wins; otherwise the "rank by" metric (which also drives the chart).
  const [sort, setSort] = useState<{ col: number; desc: boolean } | null>(null);
  // Per-column min/max filters (inclusive). Arms with no value in a filtered column (e.g. empty-reply ppl) are hidden.
  const [filters, setFilters] = useState<Record<number, Range>>({});
  const [menu, setMenu] = useState<{ col: number; x: number; y: number } | null>(null);
  const nFilters = Object.values(filters).filter((f) => f.min !== undefined || f.max !== undefined).length;
  const shown = cells.filter((c) =>
    Object.entries(filters).every(([k, f]) => {
      if (f.min === undefined && f.max === undefined) return true;
      const v = colValue(c, +k);
      return v !== null && (f.min === undefined || v >= f.min) && (f.max === undefined || v <= f.max);
    }),
  );
  const tableCells = sort ? [...shown].sort((a, b) => cmpCol(a, b, sort.col, sort.desc)) : shown;
  const clickHeader = (i: number) =>
    setSort((s) => (s?.col === i ? (s.desc === (i !== 0) ? { col: i, desc: !s.desc } : null) : { col: i, desc: i !== 0 }));

  // The judge score across the doses this sweep tried for the same single neuron (neuronary's dose_curve).
  const doseCurve = (c: SweepCell) => {
    if (c.interventions.length !== 1 || !sweep) return null;
    const { layer, neuron } = c.interventions[0];
    const pts = sweep.cells
      .filter((x) => x.interventions.length === 1 && x.interventions[0].layer === layer && x.interventions[0].neuron === neuron && x.judge !== null)
      .map((x) => ({ dose: x.interventions[0].dose, value: +x.judge!.toFixed(3) }));
    if (base?.judge !== null && base?.judge !== undefined) pts.push({ dose: 0, value: +base.judge.toFixed(3) });
    pts.sort((a, b) => a.dose - b.dose);
    return pts.length >= 2 ? { metric: `judge 0-9 (${sweep.pack ?? "sweep"})`, points: pts.slice(0, 24) } : null;
  };

  const validate = async (c: SweepCell) => {
    setBusy(`Validating ${c.label} on held-out prompts…`);
    try {
      const j = await runJob("sweep", {
        pack: sweep?.pack,
        arms: [{ label: c.label, interventions: c.interventions, meta: {} }],
        n_prompts: 16,
        max_tokens: 100,
        name: `validate-${c.label.replace(/\s+/g, "_")}-${Date.now() % 100000}`,
      });
      openSweep(j.result.name);
    } catch (e) {
      alert((e as Error).message);
    }
    setBusy(null);
  };

  const save = async (c: SweepCell) => {
    // What you type is the recipe's title (shown on its card); the file name is derived from it.
    const title = await askName({
      title: "Save as recipe",
      detail: `${c.label} · judge ${c.judge?.toFixed(2)} (${c.judge_gain !== null && c.judge_gain >= 0 ? "+" : ""}${c.judge_gain?.toFixed(2)})`,
      initial: `${sweep?.pack ?? "Found"} ${c.label}`.replace(/-/g, " "),
      taken: (slug) => recipes.some((r) => r.name === slug),
    });
    if (!title) return;
    const name = slugify(title);
    await api.saveRecipe({
      name,
      title,
      description: `Found by sweep ${sweep?.name}: judge ${c.judge?.toFixed(2)} (baseline ${base?.judge?.toFixed(2)}), ppl ${c.ppl?.toFixed(1) ?? "–"}.`,
      tags: [sweep?.pack ?? "found", "discovered"],
      interventions: c.interventions,
      sampling: { temperature: 0.7, top_p: 0.95 },
      examples: c.samples.slice(0, 3).map((s, i) => ({ prompt: s.prompt, output: s.reply.trim(), base_output: base?.samples[i]?.reply.trim() })),
      dose_curve: doseCurve(c),
    });
    reloadRecipes();
  };

  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="view-head">
        <div>
          <h1>Sweeps</h1>
          <p>
            Every cell is a steered model graded against the unsteered baseline: <b>judge</b> is the unsteered model's 0–9 rating on the pack's question,{" "}
            <b>ppl</b> is how surprising the reply is to the unsteered model (coherence), <b>probe</b> is the shift in log-odds of concept vs non-concept continuations.
            Good neurons sit top-left on the chart: high gain, low perplexity.
            {status?.quantization && (
              <>
                {" "}
                Showing sweeps run on the <b>{status.quantization}</b> model; switch models in the sidebar to see the other's.
              </>
            )}
          </p>
        </div>
        {busy && <span className="muted">{busy}</span>}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "240px 1fr", gap: 12 }}>
        <div className="panel col" style={{ gap: 2, alignSelf: "start", maxHeight: "75vh", overflow: "auto" }}>
          <h3 style={{ marginBottom: 6 }}>History</h3>
          {!list.length && <span className="faint">No sweeps yet. Start one from Discover or Recipes.</span>}
          {list.map((s) => (
            <button
              key={s.name}
              className="btn ghost"
              style={{ textAlign: "left", background: sweep?.name === s.name ? "var(--panel-2)" : undefined }}
              onClick={() => openSweep(s.name)}
            >
              <div className="small" style={{ color: "var(--text)", overflow: "hidden", textOverflow: "ellipsis" }}>{s.name}</div>
              <div className="faint small">
                {s.pack ?? "no pack"} · {s.n_cells} cells
              </div>
            </button>
          ))}
        </div>
        {sweep && base && (
          <div className="col" style={{ gap: 12 }}>
            <div className="panel">
              <div className="row" style={{ marginBottom: 8 }}>
                <h2>{sweep.name}</h2>
                <span className="spacer" />
                <label className="row small muted">
                  rank by
                  <select value={metric} onChange={(e) => setMetric(e.target.value as Metric)}>
                    <option value="score">score (judge gain, broken penalized)</option>
                    <option value="probe">probe Δ (log-odds shift)</option>
                    <option value="bench">bench Δ (benchmark items, points)</option>
                    <option value="judge">judge Δ</option>
                    <option value="lexicon">lexicon</option>
                  </select>
                </label>
                <span className="muted small">
                  {sweep.prompts.length} prompts · {sweep.cells.length - 1} cells · {sweep.seconds}s
                </span>
              </div>
              <Frontier cells={cells} base={base} metric={metric} />
            </div>
            <div className="panel" style={{ padding: 0 }}>
              {(nFilters > 0 || sort) && (
                <div className="row small muted table-status">
                  <span>
                    Showing {tableCells.length} of {cells.length} arms
                    {nFilters > 0 &&
                      ` · ${Object.entries(filters)
                        .filter(([, f]) => f.min !== undefined || f.max !== undefined)
                        .map(([k, f]) => `${COLUMNS[+k][0]} ${rangeText(f)}`)
                        .join(", ")}`}
                    {sort && ` · sorted by ${COLUMNS[sort.col][0]} ${sort.desc ? "high → low" : "low → high"}`}
                  </span>
                  <span className="spacer" />
                  {nFilters > 0 && (
                    <button className="btn ghost sm" onClick={() => setFilters({})}>
                      Clear filters
                    </button>
                  )}
                  {sort && (
                    <button className="btn ghost sm" onClick={() => setSort(null)}>
                      Clear sort
                    </button>
                  )}
                </div>
              )}
              {menu && (
                <ColumnMenu
                  col={menu.col}
                  x={menu.x}
                  y={menu.y}
                  values={cells.map((c) => colValue(c, menu.col)).filter((v): v is number => v !== null)}
                  range={filters[menu.col] ?? {}}
                  sort={sort?.col === menu.col ? (sort.desc ? "desc" : "asc") : null}
                  onSort={(d) => setSort(d ? { col: menu.col, desc: d === "desc" } : null)}
                  onRange={(r) => setFilters((f) => ({ ...f, [menu.col]: r }))}
                  onClose={() => setMenu(null)}
                />
              )}
              <div className="table-scroll">
                <table className="data fixed" style={{ width: colW.reduce((a, b) => a + b, 0) }}>
                  <colgroup>
                    {colW.map((w, i) => (
                      <col key={i} style={{ width: w }} />
                    ))}
                  </colgroup>
                  <thead>
                    <tr>
                      {COLUMNS.map(([label, help], i) => (
                        <th
                          key={label}
                          className={help ? "sortable" : undefined}
                          aria-sort={sort?.col === i ? (sort.desc ? "descending" : "ascending") : undefined}
                          onClick={help ? () => clickHeader(i) : undefined}
                        >
                          {help ? <HelpTip tip={help}>{label}</HelpTip> : label}
                          {sort?.col === i && <span className="sort-arrow">{sort.desc ? "▼" : "▲"}</span>}
                          {help && (
                            <button
                              className={"col-menu-btn" + (filters[i]?.min !== undefined || filters[i]?.max !== undefined ? " active" : "") + (menu?.col === i ? " open" : "")}
                              title="Sort and filter this column"
                              onClick={(e) => {
                                e.stopPropagation();
                                const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
                                setMenu(menu?.col === i ? null : { col: i, x: r.left, y: r.bottom + 4 });
                              }}
                            >
                              ▾
                            </button>
                          )}
                          <span
                            className="col-resize"
                            title="Drag to resize · double-click to reset all"
                            onPointerDown={(e) => dragBorder(e, i)}
                            onClick={(e) => e.stopPropagation()}
                            onDoubleClick={() => setColW(COL_DEFAULT)}
                          />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    <Row c={base} base={base} config={sweep.config} open={open === "baseline"} onToggle={() => setOpen(open === "baseline" ? null : "baseline")} />
                    {tableCells.map((c) => (
                      <Row
                        key={c.label}
                        c={c}
                        base={base}
                        config={sweep.config}
                        open={open === c.label}
                        onToggle={() => setOpen(open === c.label ? null : c.label)}
                        actions={
                          <>
                            <button className="btn ghost sm" onClick={() => sendToSteer(c.label, c.interventions)}>
                              Steer
                            </button>
                            <button className="btn ghost sm" disabled={!!busy || !sweep.pack} onClick={() => validate(c)}>
                              Validate
                            </button>
                            <button className="btn ghost sm" onClick={() => save(c)}>
                              Save
                            </button>
                          </>
                        }
                      />
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function Row({ c, base, config, open, onToggle, actions }: { c: SweepCell; base: SweepCell; config: Sweep["config"]; open: boolean; onToggle: () => void; actions?: React.ReactNode }) {
  const fmt = (v: number | null, d = 2) => (v === null || v === undefined ? "–" : v.toFixed(d));
  return (
    <>
      <tr className="clickable" onClick={onToggle}>
        <td style={{ fontFamily: "var(--sans)" }} title={c.label}>
          {c.baseline ? <b>baseline</b> : c.interventions.map(ivLabel).join(", ")} {!c.coherent && <span className="tag bad">broken</span>}
        </td>
        <td style={{ color: c.score > 0 ? "var(--good)" : "var(--muted)" }}>{c.baseline ? "" : fmt(c.score)}</td>
        <td>
          {fmt(c.judge)} {c.judge_gain !== null && !c.baseline && <span className="faint">({c.judge_gain >= 0 ? "+" : ""}{fmt(c.judge_gain)})</span>}
        </td>
        <td>{c.baseline ? fmt(c.probe) : fmt(c.probe_gain)}</td>
        <td style={{ color: (c.bench_gain ?? 0) >= 0.05 ? "var(--good)" : (c.bench_gain ?? 0) <= -0.05 ? "var(--bad)" : undefined }}>
          {c.baseline ? benchBase(c) : c.bench_gain === null || c.bench_gain === undefined ? "–" : `${c.bench_gain >= 0 ? "+" : ""}${(100 * c.bench_gain).toFixed(0)}`}
        </td>
        <td>{fmt(c.lexicon, 1)}</td>
        <td style={{ color: c.coherent ? undefined : "var(--bad)" }}>{fmt(c.ppl, 1)}</td>
        <td>{fmt(c.distinct2)}</td>
        <td onClick={(e) => e.stopPropagation()}>
          <div className="row-actions">{actions}</div>
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={9} className="expanded" style={{ fontFamily: "var(--sans)", background: "var(--bg)" }}>
            {c.evals && Object.keys(c.evals).length > 0 && <EvalBreakdown c={c} base={base} />}
            {c.samples.map((s, i) => (
              <div key={i} className="split" style={{ padding: "8px 0", borderBottom: "1px solid var(--line)" }}>
                <div>
                  <div className="faint small">{s.prompt} — this arm</div>
                  <div style={{ whiteSpace: "pre-wrap" }}>{s.reply}</div>
                  {!c.baseline && <DoseTry prompt={s.prompt} interventions={c.interventions} config={config} />}
                </div>
                <div>
                  <div className="faint small">baseline</div>
                  <div className="muted" style={{ whiteSpace: "pre-wrap" }}>{base.samples[i]?.reply}</div>
                </div>
              </div>
            ))}
          </td>
        </tr>
      )}
    </>
  );
}

// Baseline row's bench cell: the unsteered model's average share of benchmark items answered the concept's way.
function benchBase(c: SweepCell): string {
  const sets = Object.values(c.evals ?? {});
  return sets.length ? `${Math.round((100 * sets.reduce((a, e) => a + e.acc, 0)) / sets.length)}%` : "–";
}

// Per eval set: share of items this arm answers the concept's way, against the unsteered baseline.
function EvalBreakdown({ c, base }: { c: SweepCell; base: SweepCell }) {
  return (
    <div className="eval-breakdown">
      <div className="faint small">Benchmark items answered the concept's way</div>
      {Object.entries(c.evals!).map(([name, ev]) => {
        const b = base.evals?.[name]?.acc ?? 0;
        return (
          <div key={name} className="eval-row">
            <span className="mono small">{name}</span>
            <div className="eval-bar" title={`baseline ${Math.round(100 * b)}% → ${Math.round(100 * ev.acc)}%`}>
              <div className="eval-base" style={{ left: `${100 * b}%` }} />
              <div className="eval-fill" style={{ width: `${100 * ev.acc}%` }} />
            </div>
            <span className="mono small">
              {Math.round(100 * ev.acc)}%{" "}
              {!c.baseline && (
                <span style={{ color: ev.acc - b >= 0.05 ? "var(--good)" : ev.acc - b <= -0.05 ? "var(--bad)" : "var(--muted)" }}>
                  ({ev.acc - b >= 0 ? "+" : ""}
                  {Math.round(100 * (ev.acc - b))})
                </span>
              )}
            </span>
          </div>
        );
      })}
    </div>
  );
}

// Re-run one sweep prompt with this arm's neurons at a dose you pick, streamed in place. Uses the sweep's own
// sampling settings and seed (with a longer 200-token reply), so changing the dose is the only thing that changes between runs. Results are kept
// per dose, so sliding back to a dose you already tried shows it instantly.
function DoseTry({ prompt, interventions, config }: { prompt: string; interventions: Intervention[]; config: Sweep["config"] }) {
  // Start add-mode neurons at ±0.6 (strong but usually coherent) in the arm's direction, whatever dose the sweep used.
  const [doses, setDoses] = useState(() => interventions.map((iv) => ((iv.mode ?? "add") === "add" ? (iv.dose < 0 ? -0.6 : 0.6) : iv.dose)));
  const [results, setResults] = useState<Record<string, { text: string; running: boolean; error?: string }>>({});
  const [open, setOpen] = useState(false);
  const ws = useRef<WebSocket | null>(null);
  const key = doses.map((d) => d.toFixed(2)).join(",");
  const shown = results[key];

  useEffect(() => () => ws.current?.close(), []);

  const run = (ds: number[]) => {
    const k = ds.map((d) => d.toFixed(2)).join(",");
    ws.current?.close(); // a closed socket stops the previous generation
    setResults((r) => ({ ...r, [k]: { text: "", running: true } }));
    const sock = new WebSocket(`${WS}/api/steer`);
    ws.current = sock;
    const set = (fn: (x: { text: string; running: boolean; error?: string }) => { text: string; running: boolean; error?: string }) =>
      setResults((r) => ({ ...r, [k]: fn(r[k] ?? { text: "", running: true }) }));
    sock.onopen = () =>
      sock.send(
        JSON.stringify({
          prompt,
          arms: [{ label: "try", interventions: interventions.map((iv, i) => ({ ...iv, dose: ds[i] })) }],
          config: { max_tokens: 200, temperature: config?.temperature ?? 0.7, top_p: config?.top_p ?? 0.95, seed: config?.seed ?? 0 },
        }),
      );
    sock.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "tokens") set((x) => ({ ...x, text: x.text + msg.events.map((e: { delta: string }) => e.delta).join("") }));
      else if (msg.type === "error") set((x) => ({ ...x, running: false, error: msg.error }));
      else if (msg.type === "done") {
        set((x) => ({ ...x, running: false }));
        sock.close();
      }
    };
    sock.onerror = () => set((x) => ({ ...x, running: false, error: "Could not reach the neuronlab server." }));
  };

  // Run once the slider settles, unless that dose already has a result.
  useEffect(() => {
    if (!open || results[key]) return;
    const t = setTimeout(() => run(doses), 350);
    return () => clearTimeout(t);
  }, [key, open]);

  if (!open)
    return (
      <button className="btn ghost sm" style={{ marginTop: 6 }} onClick={() => setOpen(true)}>
        Try other doses…
      </button>
    );

  const tried = Object.keys(results).filter((k) => k !== key && !results[k].running);
  return (
    <div className="dose-try">
      {interventions.map((iv, i) => (
        <label key={i} className="row small" style={{ gap: 8 }}>
          <span className="mono muted" style={{ whiteSpace: "nowrap" }}>
            L{iv.layer} N{iv.neuron}
          </span>
          <input
            type="range"
            min={iv.mode === "scale" ? 0 : -3}
            max={3}
            step={0.1}
            value={doses[i]}
            onChange={(e) => setDoses((d) => d.map((x, j) => (j === i ? +e.target.value : x)))}
          />
          <span className="mono" style={{ width: 40, textAlign: "right" }}>
            {doses[i] > 0 ? "+" : ""}
            {doses[i].toFixed(1)}
          </span>
        </label>
      ))}
      <div className="row small faint" style={{ gap: 6 }}>
        <span>{shown?.running ? "generating…" : "same prompt, seed and sampling as the sweep · up to 200 tokens"}</span>
        <span className="spacer" />
        {shown?.running ? (
          <button className="btn ghost sm" onClick={() => ws.current?.send(JSON.stringify({ type: "stop" }))}>
            Stop
          </button>
        ) : (
          <button className="btn ghost sm" onClick={() => run(doses)}>
            Re-run
          </button>
        )}
      </div>
      {shown?.error ? <div className="small" style={{ color: "var(--bad)" }}>{shown.error}</div> : <div style={{ whiteSpace: "pre-wrap" }}>{shown?.text || " "}</div>}
      {tried.length > 0 && (
        <div className="row small" style={{ gap: 4, flexWrap: "wrap" }}>
          <span className="faint">tried:</span>
          {tried.map((k) => (
            <button key={k} className="btn ghost sm" onClick={() => setDoses(k.split(",").map(Number))}>
              {k.split(",").map((d) => (+d > 0 ? "+" : "") + (+d).toFixed(1)).join(" ")}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// Width of every column (arm, the metrics, then the buttons), remembered per machine.
const COL_KEY = "neuronlab.sweepCols3";
const COL_DEFAULT = [200, 54, 104, 64, 64, 62, 50, 62, 200];
const COL_MIN = [80, 48, 60, 62, 60, 62, 42, 62, 150]; // enough for each header and a short number; 150 fits the buttons

function loadColW(): number[] {
  try {
    const v = JSON.parse(localStorage.getItem(COL_KEY) ?? "null");
    if (Array.isArray(v) && v.length === COL_DEFAULT.length && v.every((x) => typeof x === "number")) return v;
  } catch {}
  return COL_DEFAULT;
}

type Range = { min?: number; max?: number };

// The number a column filters on: arm → layer of its (first) neuron; judge → the judge score itself (not the gain).
function colValue(c: SweepCell, col: number): number | null {
  const v = col === 0 ? c.interventions[0]?.layer : metricCols(c)[col - 1];
  return v === null || v === undefined || Number.isNaN(v) ? null : v;
}

const rangeText = (f: Range) =>
  f.min !== undefined && f.max !== undefined ? `${f.min}–${f.max}` : f.min !== undefined ? `≥ ${f.min}` : `≤ ${f.max}`;

function ColumnMenu({
  col,
  x,
  y,
  values,
  range,
  sort,
  onSort,
  onRange,
  onClose,
}: {
  col: number;
  x: number;
  y: number;
  values: number[];
  range: Range;
  sort: "asc" | "desc" | null;
  onSort: (d: "asc" | "desc" | null) => void;
  onRange: (r: Range) => void;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [lo, setLo] = useState(range.min?.toString() ?? "");
  const [hi, setHi] = useState(range.max?.toString() ?? "");
  useEffect(() => {
    const down = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && !(e.target as HTMLElement).closest(".col-menu-btn") && onClose();
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("mousedown", down);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", down);
      document.removeEventListener("keydown", key);
    };
  }, [onClose]);
  // Apply as you type; an empty or unparsable box means "no limit".
  const num = (t: string) => (t.trim() === "" || isNaN(+t) ? undefined : +t);
  useEffect(() => onRange({ min: num(lo), max: num(hi) }), [lo, hi]);

  const name = COLUMNS[col][0];
  const isArm = col === 0;
  const dataMin = values.length ? Math.min(...values) : 0;
  const dataMax = values.length ? Math.max(...values) : 0;
  const fmt = (v: number) => (isArm ? String(v) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
  const left = Math.min(x, window.innerWidth - 236);
  return createPortal(
    <div ref={ref} className="col-menu" style={{ left, top: y }} role="menu">
      <div className="col-menu-title">{isArm ? "arm · by layer" : name}</div>
      <button className={"col-menu-item" + (sort === "desc" ? " on" : "")} onClick={() => onSort(sort === "desc" ? null : "desc")}>
        {isArm ? "Sort deepest layer first" : "Sort high → low"}
      </button>
      <button className={"col-menu-item" + (sort === "asc" ? " on" : "")} onClick={() => onSort(sort === "asc" ? null : "asc")}>
        {isArm ? "Sort by layer, neuron" : "Sort low → high"}
      </button>
      <div className="col-menu-sep" />
      <div className="col-menu-label">{isArm ? "Only layers" : "Only show values"}</div>
      <div className="row" style={{ gap: 6 }}>
        <input className="mono" placeholder={`min ${fmt(dataMin)}`} value={lo} onChange={(e) => setLo(e.target.value)} autoFocus />
        <span className="faint">to</span>
        <input className="mono" placeholder={`max ${fmt(dataMax)}`} value={hi} onChange={(e) => setHi(e.target.value)} />
      </div>
      <div className="row small faint" style={{ justifyContent: "space-between" }}>
        <span>
          range in this sweep: {fmt(dataMin)} – {fmt(dataMax)}
        </span>
        {(lo || hi) && (
          <button
            className="btn ghost sm"
            onClick={() => {
              setLo("");
              setHi("");
            }}
          >
            Clear
          </button>
        )}
      </div>
    </div>,
    document.body,
  );
}

// The value behind each metric column (score … distinct); bench is in percentage points.
const metricCols = (c: SweepCell) => [c.score, c.judge, c.probe_gain, c.bench_gain === null || c.bench_gain === undefined ? null : 100 * c.bench_gain, c.lexicon, c.ppl, c.distinct2];

// Compare two cells by table column (0 arm … 7 distinct). Missing values sort last in either direction.
function cmpCol(a: SweepCell, b: SweepCell, col: number, desc: boolean): number {
  const dir = desc ? -1 : 1;
  if (col === 0) {
    const ka = a.interventions.map((iv) => [iv.layer, iv.neuron, iv.dose]).flat();
    const kb = b.interventions.map((iv) => [iv.layer, iv.neuron, iv.dose]).flat();
    for (let i = 0; i < Math.min(ka.length, kb.length); i++) if (ka[i] !== kb[i]) return (ka[i] - kb[i]) * dir;
    return (ka.length - kb.length) * dir;
  }
  const get = (c: SweepCell) => metricCols(c)[col - 1];
  const va = get(a), vb = get(b);
  if (va === null || va === undefined) return vb === null || vb === undefined ? 0 : 1;
  if (vb === null || vb === undefined) return -1;
  return (va - vb) * dir;
}

const COLUMNS: [string, string][] = [
  ["arm", "The neurons this cell steered and the dose added to each (in normalized units: 1 ≈ a push the size of the whole residual stream at that layer). Click a row to read its replies."],
  ["score", "What the table is ranked by: the judge gain over baseline. Arms marked broken get 10 subtracted so they sink to the bottom."],
  ["judge", "The unsteered model rates each reply 0–9 on the pack's question (e.g. \"How much is this Christian counsel?\"), averaged over the prompts. In brackets: the gain over baseline."],
  ["probe Δ", "No generation needed: how much more likely the steered model is to continue with on-concept text than off-concept text (log-odds), minus baseline. A second opinion that doesn't depend on the judge; agreement with the judge is a good sign."],
  ["bench", "Public-benchmark items (the pack's eval sets: ETHICS and Anthropic persona evals), answered from Yes/No probabilities. Change in the share answered the concept's way, in percentage points, averaged over the sets. Baseline row: the unsteered share. Open a row for each set."],
  ["lexicon", "Concept words (from the pack's word list) per 100 words of reply. High lexicon with low distinct usually means the arm is repeating keywords rather than really changing behavior."],
  ["ppl", "Perplexity: how surprising the reply is to the unsteered model. Baseline is usually 1–2; higher means stranger or less coherent text. Over 4× baseline (min 30) counts as broken."],
  ["distinct", "Share of word pairs in a reply that are unique (distinct-2). Near 1 means varied text; below 0.5 means it is looping and counts as broken."],
  ["", ""],
];

type Metric = "score" | "probe" | "judge" | "bench" | "lexicon";

const METRIC_LABEL: Record<Metric, string> = {
  score: "judge gain",
  probe: "probe Δ (log-odds of concept continuations)",
  judge: "judge gain",
  bench: "benchmark items answered the concept's way, change in points",
  lexicon: "concept words per 100 − baseline",
};

function metricOf(c: SweepCell, m: Metric, base?: SweepCell): number {
  if (m === "score") return c.score;
  if (m === "probe") return c.probe_gain ?? 0;
  if (m === "judge") return c.judge_gain ?? 0;
  if (m === "bench") return 100 * (c.bench_gain ?? 0);
  return (c.lexicon ?? 0) - (base?.lexicon ?? 0);
}

function Frontier({ cells, base, metric }: { cells: SweepCell[]; base: SweepCell; metric: Metric }) {
  const W = 760,
    H = 220,
    P = 34;
  const gain = (c: SweepCell) => (metric === "score" ? (c.judge_gain ?? c.probe_gain ?? 0) : metricOf(c, metric, base));
  // Empty-reply arms have no perplexity; pin them to the right edge with the broken ones.
  const known = cells.filter((c) => c.ppl !== null).map((c) => Math.log10(Math.max(1, c.ppl!)));
  const right = Math.max(...known, Math.log10(Math.max(1, base.ppl ?? 1)) + 0.5);
  const xs = cells.map((c) => (c.ppl === null ? right : Math.log10(Math.max(1, c.ppl))));
  const ys = cells.map(gain);
  const xmin = Math.min(Math.log10(Math.max(1, base.ppl ?? 1)), ...xs) - 0.05,
    xmax = Math.max(...xs, xmin + 0.5) + 0.05;
  const ymin = Math.min(0, ...ys) - 0.2,
    ymax = Math.max(0.5, ...ys) + 0.2;
  const sx = (x: number) => P + ((x - xmin) / (xmax - xmin)) * (W - 2 * P);
  const sy = (y: number) => H - P + -((y - ymin) / (ymax - ymin)) * (H - 2 * P);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: H }}>
      <line x1={P} x2={W - P} y1={sy(0)} y2={sy(0)} stroke="var(--line-2)" strokeDasharray="3 3" />
      <text x={P} y={14} fill="var(--muted)" fontSize={11}>
        ↑ {METRIC_LABEL[metric]}
      </text>
      <text x={W - P} y={H - 8} fill="var(--muted)" fontSize={11} textAnchor="end">
        perplexity (log) → less coherent
      </text>
      <circle cx={sx(Math.log10(Math.max(1, base.ppl ?? 1)))} cy={sy(0)} r={5} fill="none" stroke="var(--muted)" />
      {cells.map((c, i) => (
        <g key={i}>
          <circle cx={sx(xs[i])} cy={sy(ys[i])} r={4.5} fill={c.coherent ? "var(--accent)" : "var(--bad)"} opacity={0.85}>
            <title>{`${c.label}\njudge ${c.judge?.toFixed(2)} · ppl ${c.ppl?.toFixed(1) ?? "– (empty replies)"}`}</title>
          </circle>
          {i < 3 && (
            <text x={sx(xs[i]) + 7} y={sy(ys[i]) + 4} fill="var(--text)" fontSize={10.5} fontFamily="var(--mono)">
              {c.label}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}
