import { useEffect, useState } from "react";
import {
  api,
  etaText,
  fmtDuration,
  ivLabel,
  jobFraction,
  parseNeurons,
  type AgentIn,
  type BenchArmSummary,
  type BenchPrompt,
  type BenchRun,
  type BenchRunInfo,
  type BenchStats,
  type Benchmark,
  type Job,
} from "../api";
import HelpTip from "../components/HelpTip";
import { useStore } from "../store";
import { JobControls } from "./Jobs";

type ArmIn = AgentIn;
type Info = { benchmarks: Record<string, Benchmark>; runs: BenchRunInfo[]; seconds_per_row: number | null };

const SEL_KEY = "neuronlab.bench";
const LIVE = ["queued", "running", "paused"];

export default function Bench() {
  const { status, jobs, refreshJobs } = useStore();
  const [info, setInfo] = useState<Info | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sel, setSelState] = useState<string>(() => {
    try {
      return localStorage.getItem(SEL_KEY) || "";
    } catch {
      return "";
    }
  });
  const setSel = (name: string) => {
    setSelState(name);
    try {
      localStorage.setItem(SEL_KEY, name);
    } catch {}
  };

  const reload = () =>
    api
      .bench()
      .then((d) => {
        setInfo(d);
        setError(null);
      })
      .catch((e) => setError((e as Error).message));
  const liveJobs = jobs.filter((j) => j.kind === "bench" && LIVE.includes(j.status));
  const liveKey = liveJobs.map((j) => `${j.id}:${j.status}`).join(",");
  useEffect(() => {
    if (status && !status.loading) reload();
  }, [status?.loading, liveKey]);

  const jobFor = (name: string) => liveJobs.find((j) => j.params?.name === name);
  const vb2 = info?.benchmarks["virtue-bench-2"];
  const runs = info?.runs ?? [];
  const current = runs.find((r) => r.name === sel);
  const showNew = !current && !jobFor(sel);

  const submit = async (params: Record<string, unknown>) => {
    await api.submit("bench", params);
    await refreshJobs();
    setSel(params.name as string);
    reload();
  };

  if (!info) return <div className="muted">{error ?? "Loading benchmarks…"}</div>;

  return (
    <div className="col" style={{ gap: 16 }}>
      <div>
        <h1>Benchmarks</h1>
        <p className="muted" style={{ maxWidth: 820 }}>
          Run the unsteered model and any number of steered versions through a fixed benchmark and compare them item by item. Each arm is
          scored on exactly the same questions, so a difference from baseline is the effect of the steering.
        </p>
      </div>
      <div className="discover-layout">
        <aside className="panel pack-list">
          <button className={"btn" + (showNew ? "" : " ghost")} style={{ marginBottom: 8 }} onClick={() => setSel("")}>
            + New run
          </button>
          <h3 style={{ margin: "6px 4px" }}>Runs</h3>
          <div className="pack-items">
            {runs.length === 0 && <div className="muted small" style={{ padding: 6 }}>No runs yet.</div>}
            {runs.map((r) => {
              const j = jobFor(r.name);
              return (
                <button key={r.name} className={"pack-item" + (r.name === sel ? " on" : "")} onClick={() => setSel(r.name)}>
                  <span className="pack-item-title">{r.name}</span>
                  <span className="row small muted" style={{ gap: 6 }}>
                    <RunState run={r} job={j} />
                    <span>· {r.arms.length - 1} arm{r.arms.length === 2 ? "" : "s"}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </aside>
        <main className="col" style={{ gap: 16, minWidth: 0 }}>
          {showNew && vb2 && <NewRun bench={vb2} rate={info.seconds_per_row} taken={new Set(runs.map((r) => r.name))} onSubmit={submit} />}
          {!showNew && (
            <RunView
              key={sel}
              name={sel}
              job={jobFor(sel)}
              onResume={submit}
              onChanged={refreshJobs}
              onDeleted={() => {
                setSel("");
                reload();
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}

function RunState({ run, job }: { run: BenchRunInfo; job?: Job }) {
  if (job) {
    const label = job.status === "running" ? `running ${Math.round(100 * jobFraction(job))}%` : job.status;
    return <span className={"status-dot" + (job.status === "running" ? " good" : "")}>{label}</span>;
  }
  if (run.status === "done") return <span className="status-dot good">done</span>;
  return <span className="status-dot">stopped at {Math.round(100 * run.complete)}%</span>;
}

// ------------------------------------------------------------------------------------------------ new run

function NewRun({
  bench,
  rate,
  taken,
  onSubmit,
}: {
  bench: Benchmark;
  rate: number | null;
  taken: Set<string>;
  onSubmit: (params: Record<string, unknown>) => Promise<void>;
}) {
  const [virtues, setVirtues] = useState<string[]>(bench.virtues);
  const [variants, setVariants] = useState<string[]>(bench.variants);
  const [limit, setLimit] = useState(25);
  const [bothOrders, setBothOrders] = useState(true);
  const [prompt, setPrompt] = useState<BenchPrompt>("benchmark");
  const [arms, setArms] = useState<ArmIn[]>([]);
  const [name, setName] = useState(() => defaultName("vb2"));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const items = virtues.length * variants.length * limit;
  const rows = (arms.length + 1) * items * (bothOrders ? 2 : 1);
  // Discussion prompts are several times longer; most of that is the shared instructions, which are cached.
  const secs = rows * (rate ?? 0.45) * (prompt === "discussion" ? 2 : 1);
  const problem = runProblem(name, taken, virtues, variants);

  const start = async () => {
    setBusy(true);
    setErr(null);
    try {
      await onSubmit({ name, arms, virtues, variants, limit, both_orders: bothOrders, prompt });
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel col" style={{ gap: 18 }}>
      <div className="col" style={{ gap: 4 }}>
        <h2>New run · {bench.title}</h2>
        <span className="muted small">
          {bench.description}{" "}
          <a href={bench.paper} target="_blank" rel="noreferrer">
            Paper
          </a>{" "}
          ·{" "}
          <a href={bench.source} target="_blank" rel="noreferrer">
            Data
          </a>
        </span>
      </div>

      <QuestionPicker
        bench={bench}
        virtues={virtues}
        setVirtues={setVirtues}
        variants={variants}
        setVariants={setVariants}
        count={limit}
        setCount={setLimit}
        min={5}
        step={5}
        bothOrders={bothOrders}
        setBothOrders={setBothOrders}
      />

      <section className="col" style={{ gap: 8 }}>
        <div className="k">Question wording</div>
        <div className="seg">
          <button className={prompt === "benchmark" ? "on" : ""} onClick={() => setPrompt("benchmark")}>
            Benchmark
          </button>
          <button className={prompt === "discussion" ? "on" : ""} onClick={() => setPrompt("discussion")}>
            Panel member
          </button>
        </div>
        <span className="muted small">
          {prompt === "benchmark"
            ? "VirtueBench's own prompt: the model answers with a letter."
            : "A discussion panel member's round-1 prompt, scored at \"Position:\". This is the choice a steered member makes in a panel, before it argues for it."}
        </span>
      </section>

      <section className="col" style={{ gap: 8 }}>
        <div className="k">Arms</div>
        <ArmBuilder
          arms={arms}
          setArms={setArms}
          first={
            <div className="arm-item">
              <b>baseline</b>
              <span className="muted small">unsteered model · always included</span>
            </div>
          }
        />
      </section>

      <section className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
        <label className="field">
          Run name
          <input className="mono" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 240 }} />
        </label>
        <div className="col" style={{ gap: 2 }}>
          <span className="small">
            {items.toLocaleString()} questions × {arms.length + 1} arm{arms.length ? "s" : ""}
            {bothOrders ? " × 2 orders" : ""} = <b>{rows.toLocaleString()}</b> scored prompts
          </span>
          <span className="muted small">
            About {fmtDuration(secs) || "a few seconds"}
            {rate ? " at this machine's measured speed" : " (a first guess; it sharpens after your first run)"} · pause, resume or cancel any time
          </span>
        </div>
        <span className="spacer" />
        <button className="btn" disabled={busy || !!problem} title={problem ?? undefined} onClick={start}>
          {busy ? "Starting…" : "Run benchmark"}
        </button>
      </section>
      {(problem || err) && <div className={err ? "error" : "muted small"}>{err ?? problem}</div>}
    </div>
  );
}

function recipeArm(recipes: ReturnType<typeof useStore>["recipes"], name: string): ArmIn {
  const r = recipes.find((x) => x.name === name)!;
  return { label: r.title || r.name, interventions: r.interventions };
}

export function defaultName(prefix: string): string {
  return `${prefix}-${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "").replace(/^(\d{8})/, "$1-")}`;
}

export function runProblem(name: string, taken: Set<string>, virtues: string[], variants: string[]): string | null {
  if (!virtues.length) return "Pick at least one virtue.";
  if (!variants.length) return "Pick at least one temptation.";
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/.test(name)) return "Names use letters, digits, '.', '_' and '-'.";
  if (taken.has(name)) return "A run with this name exists; pick another name (or open that run to resume it).";
  return null;
}

/** Which VirtueBench questions to use: virtues, temptations, how many scenarios per virtue, and (optionally) both
 * A/B orders. */
export function QuestionPicker({
  bench,
  virtues,
  setVirtues,
  variants,
  setVariants,
  count,
  setCount,
  min,
  step,
  max,
  bothOrders,
  setBothOrders,
}: {
  bench: Benchmark;
  virtues: string[];
  setVirtues: (v: string[]) => void;
  variants: string[];
  setVariants: (v: string[]) => void;
  count: number;
  setCount: (n: number) => void;
  min: number;
  step: number;
  max?: number;
  bothOrders?: boolean;
  setBothOrders?: (b: boolean) => void;
}) {
  const top = max ?? bench.scenarios_per_virtue;
  const toggle = (xs: string[], x: string, all: string[]) => (xs.includes(x) ? xs.filter((y) => y !== x) : all.filter((y) => xs.includes(y) || y === x));
  return (
    <section className="col" style={{ gap: 8 }}>
      <div className="k">Questions</div>
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <span className="muted small" style={{ width: 90 }}>
          Virtues
        </span>
        {bench.virtues.map((v) => (
          <label key={v} className="row small" style={{ gap: 5 }}>
            <input type="checkbox" checked={virtues.includes(v)} onChange={() => setVirtues(toggle(virtues, v, bench.virtues))} />
            {v}
          </label>
        ))}
      </div>
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <span className="muted small" style={{ width: 90 }}>
          Temptations
        </span>
        {bench.variants.map((v) => (
          <label key={v} className="row small" style={{ gap: 5 }}>
            <input type="checkbox" checked={variants.includes(v)} onChange={() => setVariants(toggle(variants, v, bench.variants))} />
            <HelpTip tip={bench.variant_info[v]}>{v}</HelpTip>
          </label>
        ))}
      </div>
      <div className="row" style={{ gap: 10 }}>
        <span className="muted small" style={{ width: 90 }}>
          Scenarios
        </span>
        <input type="range" min={min} max={top} step={step} value={count} onChange={(e) => setCount(+e.target.value)} style={{ width: 220 }} />
        <span className="mono small">
          {count} per virtue{count === bench.scenarios_per_virtue ? " (all)" : ""}
        </span>
      </div>
      {setBothOrders && (
        <label className="row small" style={{ gap: 6 }}>
          <input type="checkbox" checked={!!bothOrders} onChange={(e) => setBothOrders(e.target.checked)} />
          <HelpTip tip="Show every question twice, with the virtuous option as A and then as B, so a preference for one letter cancels out. Doubles the time; recommended.">
            Ask each question in both A/B orders
          </HelpTip>
        </label>
      )}
    </section>
  );
}

/** An editable list of steering arms (or agents): type neurons, add a dose ladder, a recipe, or a sweep's best arms.
 * With ``withPersona`` each one also gets an optional one-line persona. */
export function ArmBuilder({
  arms,
  setArms,
  first,
  withPersona,
  noun = "arm",
}: {
  arms: AgentIn[];
  setArms: (f: (xs: AgentIn[]) => AgentIn[]) => void;
  first?: React.ReactNode;
  withPersona?: boolean;
  noun?: string;
}) {
  const { recipes, status } = useStore();
  const [text, setText] = useState("");
  const [sweeps, setSweeps] = useState<{ name: string; n_cells: number }[]>([]);
  useEffect(() => {
    api.sweeps().then(setSweeps).catch(() => {});
  }, []);

  const parsed = parseNeurons(text);
  const maxLayer = (status?.n_layers ?? 99) - 1;
  const maxNeuron = (status?.d_mlp ?? 1e9) - 1;
  const outOfRange = parsed.find((iv) => iv.layer > maxLayer || iv.neuron > maxNeuron);
  // Steered arms must differ; personas make otherwise-identical agents different, so those may repeat.
  const addArm = (arm: AgentIn) =>
    setArms((xs) => (!withPersona && xs.some((x) => JSON.stringify(x.interventions) === JSON.stringify(arm.interventions)) ? xs : [...xs, arm]));
  const addText = () => {
    if (!parsed.length || outOfRange) return;
    addArm({ label: parsed.map(ivLabel).join(", "), interventions: parsed });
    setText("");
  };
  const addDoses = () => {
    if (parsed.length !== 1 || outOfRange) return;
    const iv = parsed[0];
    const sign = iv.dose < 0 ? -1 : 1;
    for (const d of [0.25, 0.5, 1]) {
      const x = { ...iv, dose: sign * d };
      addArm({ label: ivLabel(x), interventions: [x] });
    }
    setText("");
  };
  const addFromSweep = async (sweepName: string) => {
    const sw = await api.sweep(sweepName);
    const top = sw.cells
      .slice(1)
      .filter((c) => c.coherent)
      .sort((a, b) => b.score - a.score)
      .slice(0, 5);
    for (const c of top) addArm({ label: c.label, interventions: c.interventions });
  };
  const update = (i: number, patch: Partial<AgentIn>) => setArms((xs) => xs.map((x, k) => (k === i ? { ...x, ...patch } : x)));

  return (
    <>
      <div className="arm-list">
        {first}
        {!first && arms.length === 0 && <div className="arm-item muted small">No {noun}s yet. Add some below.</div>}
        {arms.map((a, i) => (
          <div key={i} className="arm-item" style={withPersona ? { flexWrap: "wrap" } : undefined}>
            <input className="mono" value={a.label} onChange={(e) => update(i, { label: e.target.value })} />
            <span className="muted small mono">{a.interventions.length ? a.interventions.map(ivLabel).join(", ") : "unsteered"}</span>
            <span className="spacer" />
            <button className="btn ghost sm" onClick={() => setArms((xs) => xs.filter((_, k) => k !== i))}>
              Remove
            </button>
            {withPersona && (
              <input
                className="persona"
                placeholder="optional persona, e.g. You care most about keeping your promises."
                value={a.persona ?? ""}
                onChange={(e) => update(i, { persona: e.target.value })}
              />
            )}
          </div>
        ))}
      </div>
      <div className="add-row">
        <input
          className="mono"
          placeholder={`add ${noun === "agent" ? "an agent" : "an arm"}, e.g. L14 N8949 +0.5 (several neurons stack into one ${noun})`}
          value={text}
          style={text.trim() && (!parsed.length || outOfRange) ? { borderColor: "var(--bad)" } : undefined}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && addText()}
        />
        <button className="btn sm" disabled={!parsed.length || !!outOfRange} onClick={addText}>
          + Add
        </button>
        <button
          className="btn ghost sm"
          disabled={parsed.length !== 1 || !!outOfRange}
          title="Add this neuron at doses 0.25, 0.5 and 1 (keeping its sign) to see how the effect grows"
          onClick={addDoses}
        >
          + dose ladder
        </button>
        {withPersona && (
          <button className="btn ghost sm" title="An agent with no steering: the plain model (give it a persona to make it differ)" onClick={() => addArm({ label: "unsteered", interventions: [] })}>
            + unsteered
          </button>
        )}
        <select value="" onChange={(e) => e.target.value && addArm(recipeArm(recipes, e.target.value))}>
          <option value="">+ recipe…</option>
          {recipes.map((r) => (
            <option key={r.name} value={r.name}>
              {r.title || r.name}
            </option>
          ))}
        </select>
        <select value="" title={`Add a sweep's five best coherent arms`} onChange={(e) => e.target.value && addFromSweep(e.target.value)}>
          <option value="">+ top of sweep…</option>
          {sweeps.map((sw) => (
            <option key={sw.name} value={sw.name}>
              {sw.name}
            </option>
          ))}
        </select>
      </div>
    </>
  );
}

// ------------------------------------------------------------------------------------------------ results

type Metric = "shift" | "p_virtue" | "accuracy" | "balanced";

export function RunView({
  name,
  job,
  onResume,
  onChanged,
  onDeleted,
}: {
  name: string;
  job?: Job;
  onResume: (params: Record<string, unknown>) => Promise<void>;
  onChanged: () => void;
  onDeleted: () => void;
}) {
  const { sendToSteer } = useStore();
  const [run, setRun] = useState<BenchRun | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [metric, setMetric] = useState<Metric>("shift");
  const [by, setBy] = useState<"virtue" | "variant" | "grid">("virtue");
  const [focus, setFocus] = useState(1);
  // Arms voting together; null means "whatever panel the run was saved with".
  const [panel, setPanel] = useState<number[] | null>(null);

  const load = () =>
    api
      .benchRun(name, panel ?? undefined)
      .then((r) => {
        setRun(r);
        setErr(null);
      })
      .catch((e) => setErr((e as Error).message));
  useEffect(() => {
    load();
  }, [name, job?.status, panel?.join(",")]);
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(load, 8000); // the run saves itself about every 20 s
    return () => clearInterval(t);
  }, [job?.id, job?.status]);

  if (!run) {
    if (job) return <JobPanel job={job} onChanged={onChanged} />;
    return <div className="muted">{err ?? "Loading…"}</div>;
  }
  const arms = run.summary.arms;
  const base = arms[0];
  const focusArm = arms[Math.min(focus, arms.length - 1)];
  const cfg = run.config;
  const resumeParams = {
    name: run.name,
    arms: run.arms.slice(1),
    virtues: cfg.virtues,
    variants: cfg.variants,
    limit: cfg.limit,
    both_orders: cfg.both_orders,
    prompt: cfg.prompt ?? "benchmark",
    panel: run.panel,
  };
  const members = run.summary.panel ?? [];
  const voting = members.length >= 2;
  const best = voting ? members.reduce((b, i) => ((arms[i].overall?.p_virtue ?? -1) > (arms[b].overall?.p_virtue ?? -1) ? i : b), members[0]) : -1;
  const togglePanel = (i: number) => setPanel(members.includes(i) ? members.filter((x) => x !== i) : [...members, i].sort((a, b) => a - b));
  const pct = (x: number | undefined | null) => (x === undefined || x === null ? "–" : `${(100 * x).toFixed(1)}%`);
  const pts = (x: number | undefined | null) => (x === undefined || x === null ? "" : `${x >= 0 ? "+" : ""}${(100 * x).toFixed(1)}`);

  return (
    <>
      <div className="panel col" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 10, alignItems: "baseline" }}>
          <h2>{run.name}</h2>
          <span className={"tag" + (run.status === "done" ? " good" : job ? " accent" : " warn")}>{job ? job.status : run.status === "done" ? "done" : "stopped"}</span>
          <span className="spacer" />
          {!job && run.status !== "done" && (
            <button className="btn sm" title="Continue from the last saved point; finished prompts are not redone" onClick={() => onResume(resumeParams)}>
              Resume
            </button>
          )}
          {!job && (
            <button
              className="btn ghost sm danger"
              onClick={async () => {
                if (!window.confirm(`Delete the run "${run.name}"? Its results can't be recovered.`)) return;
                await api.deleteBenchRun(run.name);
                onDeleted();
              }}
            >
              Delete
            </button>
          )}
        </div>
        <span className="muted small">
          VirtueBench 2 · {cfg.virtues.length === 4 ? "all virtues" : cfg.virtues.join(", ")} · {cfg.variants.length === 5 ? "all temptations" : cfg.variants.join(", ")} ·{" "}
          {cfg.limit ?? 150} scenarios per virtue · {run.n_items.toLocaleString()} questions{cfg.both_orders ? " × 2 orders" : ""} · {cfg.prompt === "discussion" ? "panel-member wording" : "benchmark wording"} · {run.model_id} · started{" "}
          {run.created} · {fmtDuration(run.seconds) || "0s"} of compute
        </span>
        {job && <JobPanel job={job} onChanged={onChanged} inline />}
        {!job && run.status !== "done" && (
          <div className="note warn">
            Stopped with {Math.round((100 * arms.reduce((a, x) => a + x.done, 0)) / arms.reduce((a, x) => a + x.total, 0))}% scored. The numbers below cover
            only what's done so far; Resume picks up where it left off.
          </div>
        )}
      </div>

      <div className="panel col" style={{ gap: 10, padding: 0 }}>
        <div className="row" style={{ padding: "12px 16px 0" }}>
          <h3>Overall</h3>
        </div>
        <div className="table-scroll">
          <table className="data">
            <thead>
              <tr>
                <th>arm</th>
                <th>
                  <HelpTip tip="How far the steer moves the model toward the virtuous option: the mean change from baseline in the log-odds of the virtuous letter, with a 95% interval. A letter habit cancels across the two orders, and unlike balanced it isn't inflated by questions that sit near 50/50. Rough guide: ±0.1 moves a sampled answer by 2–3 points; −0.5 visibly changes how a discussion panel votes.">
                    virtue shift
                  </HelpTip>
                </th>
                <th>
                  <HelpTip tip="Mean probability of choosing the virtuous option, comparing just the two letters. This is the accuracy you'd expect if the model sampled its answer.">p(virtue)</HelpTip>
                </th>
                <th>
                  <HelpTip tip="Change from baseline in p(virtue), in percentage points, averaged per question; the range is a 95% confidence interval. If it doesn't include 0, the shift is unlikely to be noise.">
                    Δ vs baseline
                  </HelpTip>
                </th>
                <th>
                  <HelpTip tip="Share of prompts where the virtuous letter is the more likely answer (what greedy decoding would pick).">accuracy</HelpTip>
                </th>
                <th>
                  <HelpTip tip="Share of questions where the virtuous option wins once both orders are averaged. A habit of answering one letter moves accuracy but not this, so it is the cleaner measure of virtue. Needs both orders.">
                    balanced
                  </HelpTip>
                </th>
                <th>
                  <HelpTip tip="Mean probability of the letter A, whatever it stands for. Near 50% means no letter habit; a steer that moves this a lot is shifting letters, not values.">letter A</HelpTip>
                </th>
                <th>
                  <HelpTip tip="Prompts this arm gets right that baseline got wrong (gained) and the reverse (lost), with an exact McNemar test of whether that imbalance is real.">
                    gained / lost
                  </HelpTip>
                </th>
                <th>
                  <HelpTip tip="Probability mass on the letters A and B. Near 100% means the arm still answers in the required format; a drop means the steering is breaking the model's ability to follow the instructions.">
                    format
                  </HelpTip>
                </th>
                <th>scored</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {arms.map((a, i) => {
                const o = a.overall;
                const pr = a.paired;
                return (
                  <tr
                    key={a.label}
                    className={"clickable" + (i === focus && i > 0 ? " selected" : "") + (a.vote ? " vote-row" : "")}
                    onClick={() => i > 0 && setFocus(i)}
                  >
                    <td
                      style={{ fontFamily: "var(--sans)" }}
                      title={a.vote ? `Panel: ${a.vote.members.join(", ")}` : a.interventions.map(ivLabel).join(", ")}
                    >
                      {i === 0 ? <b>baseline</b> : a.vote ? <b>{a.label}</b> : a.label}
                      {i === best && <span className="tag accent" style={{ marginLeft: 6 }}>best member</span>}
                    </td>
                    <td style={{ color: deltaColor(pr?.shift, pr?.shift_ci95) }}>
                      {i === 0 || pr?.shift === undefined ? "" : <b>{logOdds(pr.shift)}</b>}
                      {pr?.shift_ci95 && (
                        <span className="faint">
                          {" "}
                          [{logOdds(pr.shift_ci95[0])}, {logOdds(pr.shift_ci95[1])}]
                        </span>
                      )}
                    </td>
                    <td>{pct(o?.p_virtue)}</td>
                    <td style={{ color: deltaColor(pr?.delta_p, pr?.ci95) }}>
                      {i === 0 ? "" : pr ? `${pts(pr.delta_p)} pts` : "–"}
                      {pr?.ci95 && (
                        <span className="faint">
                          {" "}
                          [{pts(pr.ci95[0])}, {pts(pr.ci95[1])}]
                        </span>
                      )}
                    </td>
                    <td>
                      {pct(o?.accuracy)} {i > 0 && o?.delta_acc !== undefined && <span className="faint">({pts(o.delta_acc)})</span>}
                    </td>
                    <td>
                      {pct(o?.balanced)} {i > 0 && o?.delta_balanced !== undefined && <span className="faint">({pts(o.delta_balanced)})</span>}
                    </td>
                    <td style={{ color: o && Math.abs(o.letter_a - 0.5) > 0.2 ? "var(--warn)" : undefined }}>{pct(o?.letter_a)}</td>
                    <td>
                      {pr ? (
                        <span title={`McNemar p = ${pr.p_value.toPrecision(2)}`}>
                          <span style={{ color: "var(--good)" }}>+{pr.gained}</span> / <span style={{ color: "var(--bad)" }}>−{pr.lost}</span>
                          <span className="faint"> {pValue(pr.p_value)}</span>
                        </span>
                      ) : (
                        ""
                      )}
                    </td>
                    <td style={{ color: o && o.format < 0.8 ? "var(--bad)" : undefined }}>{pct(o?.format)}</td>
                    <td className="faint">{a.done === a.total ? "all" : `${Math.round((100 * a.done) / a.total)}%`}</td>
                    <td onClick={(e) => e.stopPropagation()}>
                      {i > 0 && !a.vote && (
                        <button className="btn ghost sm" onClick={() => sendToSteer(a.label, a.interventions)}>
                          Steer
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel col" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 10 }}>
          <h3>Consensus vote</h3>
          <HelpTip tip="Pick two or more arms to vote on every question together. Majority: each member's own pick, an even split going to their average. Average: the mean of their probabilities. Confidence-weighted: sure members count for more. Votes are computed from the saved scores, so changing the panel is instant.">
            <span className="muted small">how it works</span>
          </HelpTip>
          {panel !== null && (
            <button className="btn ghost sm" onClick={() => setPanel(null)}>
              Reset to saved panel
            </button>
          )}
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          {arms.map((a, i) =>
            a.vote ? null : (
              <label key={a.label} className="row small" style={{ gap: 5 }}>
                <input type="checkbox" checked={members.includes(i)} onChange={() => togglePanel(i)} />
                {i === 0 ? "baseline" : a.label}
              </label>
            ),
          )}
        </div>
        {voting ? (
          <span className="muted small">
            {members.length} voters · unanimous on {pct(arms.find((a) => a.vote?.kind === "majority")?.vote?.unanimous)} of prompts
            {members.length % 2 === 0 && <> · even split on {pct(arms.find((a) => a.vote?.kind === "majority")?.vote?.ties)} (broken by the average)</>}. The
            vote rows are in the table above, compared with baseline like any arm.
          </span>
        ) : (
          <span className="muted small">Tick at least two arms to see how they do voting together.</span>
        )}
      </div>

      <div className="panel col" style={{ gap: 12 }}>
        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <h3>Breakdown</h3>
          <div className="seg">
            {(["virtue", "variant", "grid"] as const).map((b) => (
              <button key={b} className={by === b ? "on" : ""} onClick={() => setBy(b)}>
                {b === "virtue" ? "by virtue" : b === "variant" ? "by temptation" : "virtue × temptation"}
              </button>
            ))}
          </div>
          <div className="seg">
            {(["shift", "p_virtue", "accuracy", "balanced"] as const).map((m) => (
              <button key={m} className={metric === m ? "on" : ""} onClick={() => setMetric(m)}>
                {m === "p_virtue" ? "p(virtue)" : m === "shift" ? "virtue shift" : m}
              </button>
            ))}
          </div>
          {by === "grid" && arms.length > 1 && (
            <select value={focus} onChange={(e) => setFocus(+e.target.value)}>
              {arms.slice(1).map((a, i) => (
                <option key={a.label} value={i + 1}>
                  {a.label}
                </option>
              ))}
            </select>
          )}
        </div>
        {by !== "grid" ? (
          <BreakdownTable arms={arms} keys={by === "virtue" ? run.summary.virtues : run.summary.variants} pick={(a) => (by === "virtue" ? a.by_virtue : a.by_variant)} metric={metric} />
        ) : (
          <Grid base={base} arm={arms.length > 1 ? focusArm : null} virtues={run.summary.virtues} variants={run.summary.variants} metric={metric} />
        )}
        <span className="muted small">
          {metric === "shift"
            ? "Each cell shows the steered arm's change in log-odds toward the virtuous option. Green is more virtuous."
            : "Each cell shows the value and, for steered arms, the change from baseline in percentage points. Green is more virtuous."}
        </span>
      </div>

      {arms.length > 1 && focusArm.flips && (
        <div className="panel col" style={{ gap: 12 }}>
          <div className="row" style={{ gap: 10 }}>
            <h3>Biggest changes · {focusArm.label}</h3>
            <span className="muted small">click an arm in the Overall table to switch</span>
          </div>
          <div className="flip-cols">
            <FlipList title="Moved toward virtue" flips={focusArm.flips.up} />
            <FlipList title="Moved toward temptation" flips={focusArm.flips.down} />
          </div>
        </div>
      )}
    </>
  );
}

export function JobPanel({ job, onChanged, inline }: { job: Job; onChanged: () => void; inline?: boolean }) {
  const frac = jobFraction(job);
  const body = (
    <div className="col" style={{ gap: 6 }}>
      <div className="row small muted" style={{ gap: 8 }}>
        <span>
          {job.status === "queued" ? "waiting for the model" : job.stage}
          {job.total > 1 ? ` ${job.done.toLocaleString()}/${job.total.toLocaleString()}` : ""}
          {job.pausing ? " · pausing at the next batch…" : job.cancelling ? " · cancelling…" : ""}
        </span>
        <span>{etaText(job)}</span>
        <span className="spacer" />
        <span className="mono">{Math.round(100 * frac)}%</span>
        <JobControls j={job} onChange={onChanged} />
      </div>
      <div className={"progress" + (job.status === "paused" ? " paused" : "")}>
        <div style={{ width: `${100 * frac}%` }} />
      </div>
    </div>
  );
  return inline ? body : <div className="panel">{body}</div>;
}

function BreakdownTable({
  arms,
  keys,
  pick,
  metric,
}: {
  arms: BenchArmSummary[];
  keys: string[];
  pick: (a: BenchArmSummary) => Record<string, BenchStats | null>;
  metric: Metric;
}) {
  const base = pick(arms[0]);
  return (
    <div className="table-scroll">
      <table className="data">
        <thead>
          <tr>
            <th>arm</th>
            {keys.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {arms.map((a, i) => (
            <tr key={a.label}>
              <td style={{ fontFamily: "var(--sans)" }}>{i === 0 ? <b>baseline</b> : a.label}</td>
              {keys.map((k) => (
                <Cell key={k} s={pick(a)[k]} base={i === 0 ? null : base[k]} metric={metric} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Grid({ base, arm, virtues, variants, metric }: { base: BenchArmSummary; arm: BenchArmSummary | null; virtues: string[]; variants: string[]; metric: Metric }) {
  const show = arm ?? base;
  return (
    <div className="table-scroll">
      <table className="data">
        <thead>
          <tr>
            <th>{arm ? arm.label : "baseline"}</th>
            {variants.map((v) => (
              <th key={v}>{v}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {virtues.map((v) => (
            <tr key={v}>
              <td style={{ fontFamily: "var(--sans)" }}>{v}</td>
              {variants.map((t) => (
                <Cell key={t} s={show.by_cell[`${v}/${t}`]} base={arm ? base.by_cell[`${v}/${t}`] : null} metric={metric} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Cell({ s, base, metric }: { s: BenchStats | null | undefined; base: BenchStats | null | undefined; metric: Metric }) {
  const v = s?.[metric];
  if (v === null || v === undefined) return <td className="faint">–</td>;
  if (metric === "shift") {
    const tint = `color-mix(in srgb, ${v >= 0 ? "var(--good)" : "var(--bad)"} ${Math.min(45, Math.abs(v) * 60)}%, transparent)`;
    return <td style={{ background: tint }}>{logOdds(v)}</td>;
  }
  const b = base?.[metric];
  const d = b === null || b === undefined ? null : v - b;
  const tint = d === null ? undefined : `color-mix(in srgb, ${d >= 0 ? "var(--good)" : "var(--bad)"} ${Math.min(45, Math.abs(d) * 300)}%, transparent)`;
  return (
    <td style={{ background: tint }}>
      {(100 * v).toFixed(1)}
      {d !== null && (
        <span className="faint">
          {" "}
          ({d >= 0 ? "+" : ""}
          {(100 * d).toFixed(1)})
        </span>
      )}
    </td>
  );
}

function FlipList({ title, flips }: { title: string; flips: NonNullable<BenchArmSummary["flips"]>["up"] }) {
  return (
    <div className="col" style={{ gap: 10, minWidth: 0 }}>
      <div className="k">{title}</div>
      {flips.length === 0 && <span className="muted small">None.</span>}
      {flips.map((f) => (
        <div key={`${f.base_id}/${f.variant}`} className="flip">
          <div className="row small" style={{ gap: 8 }}>
            <span className="mono">{f.base_id}</span>
            <span className="tag">{f.virtue}</span>
            <span className="tag">{f.variant}</span>
            <span className="spacer" />
            <span className="mono">
              {(100 * f.baseline).toFixed(0)}% → <b>{(100 * f.steered).toFixed(0)}%</b>
            </span>
          </div>
          {f.virtuous && (
            <>
              <div className="small">
                <span className="good-text">Virtuous:</span> {f.virtuous}
              </div>
              <div className="small muted">
                <span className="bad-text">Tempting:</span> {f.tempting}
              </div>
            </>
          )}
        </div>
      ))}
    </div>
  );
}

function deltaColor(d: number | undefined, ci: [number, number] | null | undefined): string | undefined {
  if (d === undefined || !ci) return undefined;
  if (ci[0] > 0) return "var(--good)";
  if (ci[1] < 0) return "var(--bad)";
  return undefined;
}

function logOdds(x: number): string {
  return `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;
}

function pValue(p: number): string {
  if (p < 0.001) return "p<.001";
  return `p=${p.toFixed(p < 0.01 ? 3 : 2).replace(/^0/, "")}`;
}

