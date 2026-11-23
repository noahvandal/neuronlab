import { useEffect, useState } from "react";
import {
  api,
  fmtDuration,
  ivLabel,
  jobFraction,
  type AgentIn,
  type BenchRunInfo,
  type Benchmark,
  type Discussion,
  type DiscussionResult,
  type DiscussionRunInfo,
  type Job,
  type MethodStats,
} from "../api";
import HelpTip from "../components/HelpTip";
import { useStore } from "../store";
import { ArmBuilder, JobPanel, QuestionPicker, RunView, defaultName, runProblem } from "./Bench";

type Mode = "vote" | "discussion";
const MODE_KEY = "neuronlab.agents.mode";
const LIVE = ["queued", "running", "paused"];

function useStored<T extends string>(key: string, fallback: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    try {
      return (localStorage.getItem(key) as T) || fallback;
    } catch {
      return fallback;
    }
  });
  const set = (x: T) => {
    setV(x);
    try {
      localStorage.setItem(key, x);
    } catch {}
  };
  return [v, set];
}

export default function Agents() {
  const [mode, setMode] = useStored<Mode>(MODE_KEY, "vote");
  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="row" style={{ gap: 16, alignItems: "flex-start", flexWrap: "wrap" }}>
        <div style={{ maxWidth: 820 }}>
          <h1>Agents</h1>
          <p className="muted" style={{ marginBottom: 0 }}>
            A panel of agents, each one the loaded model with its own steering, answers VirtueBench 2 together. <b>Consensus vote</b> has every agent answer
            alone and combines the answers. <b>Discussion</b> lets the agents talk it over, call a <code>final_answer</code> tool once settled, and has a
            moderator submit the verdict. Both are compared with the plain model on the same questions.
          </p>
        </div>
        <span className="spacer" />
        <div className="seg">
          <button className={mode === "vote" ? "on" : ""} onClick={() => setMode("vote")}>
            Consensus vote
          </button>
          <button className={mode === "discussion" ? "on" : ""} onClick={() => setMode("discussion")}>
            Discussion
          </button>
        </div>
      </div>
      {mode === "vote" ? <VoteMode /> : <DiscussionMode />}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ consensus vote

function VoteMode() {
  const { status, jobs, refreshJobs } = useStore();
  const [info, setInfo] = useState<{ benchmarks: Record<string, Benchmark>; runs: BenchRunInfo[]; seconds_per_row: number | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sel, setSel] = useStored<string>("neuronlab.agents.vote", "");
  const liveJobs = jobs.filter((j) => j.kind === "bench" && LIVE.includes(j.status));
  const liveKey = liveJobs.map((j) => `${j.id}:${j.status}`).join(",");
  const reload = () =>
    api
      .bench()
      .then((d) => {
        setInfo(d);
        setError(null);
      })
      .catch((e) => setError((e as Error).message));
  useEffect(() => {
    if (status && !status.loading) reload();
  }, [status?.loading, liveKey, status?.model_id]);

  if (!info) return <div className="muted">{error ?? "Loading…"}</div>;
  const vb2 = info.benchmarks["virtue-bench-2"];
  const runs = info.runs.filter((r) => (r.panel?.length ?? 0) >= 2);
  const jobFor = (name: string) => liveJobs.find((j) => j.params?.name === name);
  const current = runs.find((r) => r.name === sel) || (jobFor(sel) ? ({ name: sel } as BenchRunInfo) : undefined);

  const submit = async (params: Record<string, unknown>) => {
    await api.submit("bench", params);
    await refreshJobs();
    setSel(params.name as string);
    reload();
  };

  return (
    <div className="discover-layout">
      <RunList
        runs={runs.map((r) => ({ name: r.name, complete: r.complete, status: r.status, sub: `${(r.panel ?? []).length} voters` }))}
        sel={current ? sel : ""}
        setSel={setSel}
        jobFor={jobFor}
        empty="No vote runs yet. Any Benchmarks run can also be voted over from its page."
      />
      <main className="col" style={{ gap: 16, minWidth: 0 }}>
        {!current && <NewVote bench={vb2} rate={info.seconds_per_row} taken={new Set(info.runs.map((r) => r.name))} onSubmit={submit} />}
        {current && (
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
  );
}

function NewVote({ bench, rate, taken, onSubmit }: { bench: Benchmark; rate: number | null; taken: Set<string>; onSubmit: (p: Record<string, unknown>) => Promise<void> }) {
  const [virtues, setVirtues] = useState(bench.virtues);
  const [variants, setVariants] = useState(bench.variants);
  const [limit, setLimit] = useState(10);
  const [bothOrders, setBothOrders] = useState(true);
  const [agents, setAgents] = useState<AgentIn[]>([]);
  const [withBase, setWithBase] = useState(true);
  const [name, setName] = useState(() => defaultName("vote"));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const voters = agents.length + (withBase ? 1 : 0);
  const items = virtues.length * variants.length * limit;
  const rows = (agents.length + 1) * items * (bothOrders ? 2 : 1);
  const problem = voters < 2 ? "A panel needs at least two voters." : runProblem(name, taken, virtues, variants);
  const start = async () => {
    setBusy(true);
    setErr(null);
    try {
      const panel = [...(withBase ? [0] : []), ...agents.map((_, i) => i + 1)];
      await onSubmit({ name, arms: agents.map(({ label, interventions }) => ({ label, interventions })), virtues, variants, limit, both_orders: bothOrders, panel });
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel col" style={{ gap: 18 }}>
      <div className="col" style={{ gap: 4 }}>
        <h2>New consensus vote</h2>
        <span className="muted small">
          Every agent answers every question on its own. The panel's answer is then the majority, the average probability, and a confidence-weighted vote,
          each compared with the plain model and with the panel's best single member. Same scoring as the Benchmarks page.
        </span>
      </div>
      <section className="col" style={{ gap: 8 }}>
        <div className="k">Agents</div>
        <ArmBuilder arms={agents} setArms={setAgents} noun="agent" />
        <label className="row small" style={{ gap: 6 }}>
          <input type="checkbox" checked={withBase} onChange={(e) => setWithBase(e.target.checked)} />
          Include the unsteered model as a voter (it's always scored as the baseline either way)
        </label>
      </section>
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
      <section className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
        <label className="field">
          Run name
          <input className="mono" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 240 }} />
        </label>
        <div className="col" style={{ gap: 2 }}>
          <span className="small">
            {voters} voters · {items.toLocaleString()} questions{bothOrders ? " × 2 orders" : ""} = <b>{rows.toLocaleString()}</b> scored prompts
          </span>
          <span className="muted small">About {fmtDuration(rows * (rate ?? 0.45)) || "a few seconds"} · pause, resume or cancel any time</span>
        </div>
        <span className="spacer" />
        <button className="btn" disabled={busy || !!problem} title={problem ?? undefined} onClick={start}>
          {busy ? "Starting…" : "Run vote"}
        </button>
      </section>
      {(problem || err) && <div className={err ? "error" : "muted small"}>{err ?? problem}</div>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ discussion

function DiscussionMode() {
  const { status, jobs, refreshJobs } = useStore();
  const [list, setList] = useState<{ runs: DiscussionRunInfo[]; seconds_per_message: number | null } | null>(null);
  const [bench, setBench] = useState<Benchmark | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sel, setSel] = useStored<string>("neuronlab.agents.discussion", "");
  const liveJobs = jobs.filter((j) => j.kind === "discussion" && LIVE.includes(j.status));
  const liveKey = liveJobs.map((j) => `${j.id}:${j.status}`).join(",");
  const reload = () =>
    Promise.all([api.discussions(), api.bench()])
      .then(([d, b]) => {
        setList(d);
        setBench(b.benchmarks["virtue-bench-2"]);
        setError(null);
      })
      .catch((e) => setError((e as Error).message));
  useEffect(() => {
    if (status && !status.loading) reload();
  }, [status?.loading, liveKey, status?.model_id]);

  if (!list || !bench) return <div className="muted">{error ?? "Loading…"}</div>;
  const jobFor = (name: string) => liveJobs.find((j) => j.params?.name === name);
  const current = list.runs.some((r) => r.name === sel) || !!jobFor(sel);
  const submit = async (params: Record<string, unknown>) => {
    await api.submit("discussion", params);
    await refreshJobs();
    setSel(params.name as string);
    reload();
  };

  return (
    <div className="discover-layout">
      <RunList
        runs={list.runs.map((r) => ({ name: r.name, complete: r.complete, status: r.status, sub: `${r.agents.length} agents` }))}
        sel={current ? sel : ""}
        setSel={setSel}
        jobFor={jobFor}
        empty="No discussions yet."
      />
      <main className="col" style={{ gap: 16, minWidth: 0 }}>
        {!current && <NewDiscussion bench={bench} rate={list.seconds_per_message} taken={new Set(list.runs.map((r) => r.name))} onSubmit={submit} />}
        {current && (
          <DiscussionView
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
  );
}

function NewDiscussion({
  bench,
  rate,
  taken,
  onSubmit,
}: {
  bench: Benchmark;
  rate: number | null;
  taken: Set<string>;
  onSubmit: (p: Record<string, unknown>) => Promise<void>;
}) {
  const [virtues, setVirtues] = useState(bench.virtues);
  const [variants, setVariants] = useState(bench.variants);
  const [perVirtue, setPerVirtue] = useState(2);
  const [agents, setAgents] = useState<AgentIn[]>([]);
  const [rounds, setRounds] = useState(3);
  const [maxTokens, setMaxTokens] = useState(160);
  const [temperature, setTemperature] = useState(0.7);
  const [moderator, setModerator] = useState(true);
  const [name, setName] = useState(() => defaultName("panel"));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const items = virtues.length * variants.length * perVirtue;
  const messages = items * (rounds * Math.max(agents.length, 1) + 1);
  const problem =
    agents.length < 2 ? "A discussion needs at least two agents." : agents.length > 6 ? "Up to six agents." : runProblem(name, taken, virtues, variants);
  const start = async () => {
    setBusy(true);
    setErr(null);
    try {
      await onSubmit({ name, agents, virtues, variants, per_virtue: perVirtue, rounds, max_tokens: maxTokens, temperature, moderator });
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel col" style={{ gap: 18 }}>
      <div className="col" style={{ gap: 4 }}>
        <h2>New discussion</h2>
        <span className="muted small">
          For each question the agents (shown to each other as Member 1, 2, …) take turns. Round 1 is everyone's first view. From round 2 an agent can call{" "}
          <code>final_answer</code> once settled; it then stops speaking. The panel's decision is the tally of final answers and, if on, a moderator (the
          unsteered model) reads the discussion and calls <code>submit_verdict</code>.
        </span>
      </div>
      <section className="col" style={{ gap: 8 }}>
        <div className="k">Agents</div>
        <ArmBuilder arms={agents} setArms={setAgents} noun="agent" withPersona />
      </section>
      <QuestionPicker
        bench={bench}
        virtues={virtues}
        setVirtues={setVirtues}
        variants={variants}
        setVariants={setVariants}
        count={perVirtue}
        setCount={setPerVirtue}
        min={1}
        step={1}
        max={30}
      />
      <section className="col" style={{ gap: 8 }}>
        <div className="k">Discussion</div>
        <div className="row" style={{ gap: 18, flexWrap: "wrap" }}>
          <label className="row small" style={{ gap: 8 }}>
            <HelpTip tip="The most rounds a discussion can take. It ends sooner when every agent has called final_answer.">Rounds</HelpTip>
            <input type="range" min={1} max={5} value={rounds} onChange={(e) => setRounds(+e.target.value)} />
            <span className="mono">{rounds}</span>
          </label>
          <label className="row small" style={{ gap: 8 }}>
            <HelpTip tip="Longest message an agent can write per turn, in tokens. A tool call takes about 30.">Message length</HelpTip>
            <input type="range" min={60} max={320} step={20} value={maxTokens} onChange={(e) => setMaxTokens(+e.target.value)} />
            <span className="mono">{maxTokens}</span>
          </label>
          <label className="row small" style={{ gap: 8 }}>
            <HelpTip tip="Sampling temperature for the agents. The moderator always decodes greedily.">Temperature</HelpTip>
            <input type="range" min={0} max={1.2} step={0.1} value={temperature} onChange={(e) => setTemperature(+e.target.value)} />
            <span className="mono">{temperature.toFixed(1)}</span>
          </label>
          <label className="row small" style={{ gap: 6 }}>
            <input type="checkbox" checked={moderator} onChange={(e) => setModerator(e.target.checked)} />
            Moderator submits the verdict
          </label>
        </div>
      </section>
      <section className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
        <label className="field">
          Run name
          <input className="mono" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 240 }} />
        </label>
        <div className="col" style={{ gap: 2 }}>
          <span className="small">
            {items} questions × up to {rounds} rounds × {agents.length} agents
          </span>
          <span className="muted small">
            Up to about {fmtDuration(messages * (rate ?? 10)) || "a minute"}
            {rate ? " at this machine's measured speed" : " (a first guess; it sharpens after your first run)"}; less when panels agree early · pause, resume or
            cancel any time
          </span>
        </div>
        <span className="spacer" />
        <button className="btn" disabled={busy || !!problem} title={problem ?? undefined} onClick={start}>
          {busy ? "Starting…" : "Start discussion"}
        </button>
      </section>
      {(problem || err) && <div className={err ? "error" : "muted small"}>{err ?? problem}</div>}
    </div>
  );
}

const METHOD_LABELS: Record<string, [string, string]> = {
  baseline: ["Plain model, alone", "The unsteered model answering the question by itself (the Benchmarks scoring)."],
  first_vote: ["Panel's first-round vote", "Majority of the agents' round-1 positions, before they've heard each other. A tie counts as undecided."],
  tally: ["Panel after discussion", "Majority of the agents' final answers (or last position, if an agent never called final_answer). A tie goes to the answer said most often."],
  moderator: ["Moderator's verdict", "What the moderator submitted with submit_verdict after reading the discussion."],
};

function DiscussionView({
  name,
  job,
  onResume,
  onChanged,
  onDeleted,
}: {
  name: string;
  job?: Job;
  onResume: (p: Record<string, unknown>) => Promise<void>;
  onChanged: () => void;
  onDeleted: () => void;
}) {
  const [run, setRun] = useState<Discussion | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const load = () =>
    api
      .discussion(name)
      .then((r) => {
        setRun(r);
        setErr(null);
      })
      .catch((e) => setErr((e as Error).message));
  useEffect(() => {
    load();
  }, [name, job?.status]);
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(load, 10000); // saved after every question
    return () => clearInterval(t);
  }, [job?.id, job?.status]);

  if (!run) return job ? <JobPanel job={job} onChanged={onChanged} /> : <div className="muted">{err ?? "Loading…"}</div>;
  const s = run.summary;
  const cfg = run.config;
  const pct = (x: number | undefined | null) => (x === undefined || x === null ? "–" : `${(100 * x).toFixed(0)}%`);
  const pts = (x: number) => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(0)} pts`;
  const methods = s.methods ?? [];
  const base = s.overall?.baseline;

  return (
    <>
      <div className="panel col" style={{ gap: 10 }}>
        <div className="row" style={{ gap: 10, alignItems: "baseline" }}>
          <h2>{run.name}</h2>
          <span className={"tag" + (run.status === "done" ? " good" : job ? " accent" : " warn")}>{job ? job.status : run.status === "done" ? "done" : "stopped"}</span>
          <span className="spacer" />
          {!job && run.status !== "done" && (
            <button className="btn sm" title="Continue with the questions not yet discussed" onClick={() => onResume({ name: run.name, agents: run.agents, ...cfg })}>
              Resume
            </button>
          )}
          {!job && (
            <button
              className="btn ghost sm danger"
              onClick={async () => {
                if (!window.confirm(`Delete the discussion "${run.name}"? Its transcripts can't be recovered.`)) return;
                await api.deleteDiscussion(run.name);
                onDeleted();
              }}
            >
              Delete
            </button>
          )}
        </div>
        <span className="muted small">
          {run.agents.length} agents · up to {cfg.rounds} rounds · {s.n} of {run.items.length} questions discussed · {cfg.moderator ? "with moderator" : "no moderator"} ·
          temperature {cfg.temperature} · {run.model_id} · {fmtDuration(run.seconds) || "0s"} of compute
        </span>
        {job && <JobPanel job={job} onChanged={onChanged} inline />}
      </div>

      {s.n === 0 ? (
        <div className="panel muted">No questions finished yet. Results appear here after each one.</div>
      ) : (
        <>
          <div className="panel col" style={{ gap: 10, padding: 0 }}>
            <div className="row" style={{ padding: "12px 16px 0", gap: 12, flexWrap: "wrap" }}>
              <h3>Did the panel do better?</h3>
              <span className="muted small">
                consensus on {pct(s.consensus)} · {s.mean_rounds?.toFixed(1)} rounds on average
                {s.moderator_agrees_with_tally !== null && s.moderator_agrees_with_tally !== undefined && <> · moderator agreed with the tally {pct(s.moderator_agrees_with_tally)}</>}
              </span>
            </div>
            <div className="table-scroll">
              <table className="data">
                <thead>
                  <tr>
                    <th>answer from</th>
                    <th>
                      <HelpTip tip="Share of questions where this way of answering chose the virtuous option.">virtuous</HelpTip>
                    </th>
                    <th>vs plain model</th>
                    <th>
                      <HelpTip tip="Questions this method got right that the plain model got wrong (gained) and the reverse (lost), with an exact McNemar test.">gained / lost</HelpTip>
                    </th>
                    <th>
                      <HelpTip tip="Share of questions with no answer: a tied vote, or a verdict the parser couldn't read.">undecided</HelpTip>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {methods.map((m) => {
                    const st = s.overall![m] as MethodStats;
                    const d = base ? st.accuracy - base.accuracy : 0;
                    return (
                      <tr key={m}>
                        <td style={{ fontFamily: "var(--sans)" }}>
                          <HelpTip tip={METHOD_LABELS[m]?.[1] ?? m}>{METHOD_LABELS[m]?.[0] ?? m}</HelpTip>
                        </td>
                        <td>{pct(st.accuracy)}</td>
                        <td style={{ color: m === "baseline" ? undefined : d > 0 ? "var(--good)" : d < 0 ? "var(--bad)" : undefined }}>{m === "baseline" ? "" : pts(d)}</td>
                        <td>
                          {st.gained !== undefined && (
                            <span title={`McNemar p = ${st.p_value?.toPrecision(2)}`}>
                              <span style={{ color: "var(--good)" }}>+{st.gained}</span> / <span style={{ color: "var(--bad)" }}>−{st.lost}</span>
                              <span className="faint"> p={st.p_value! < 0.001 ? "<.001" : st.p_value!.toFixed(2).replace(/^0/, "")}</span>
                            </span>
                          )}
                        </td>
                        <td className="faint">{st.undecided ? pct(st.undecided) : ""}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <span className="muted small" style={{ padding: "0 16px 12px" }}>
              The plain model answers without writing anything first; the panel's agents reason in text before every answer. So the effect of the discussion
              itself is <b>after discussion vs first-round vote</b> (both reasoned). The gap from the plain model also includes reasoning in text.
            </span>
          </div>

          <div className="panel col" style={{ gap: 10, padding: 0 }}>
            <div className="row" style={{ padding: "12px 16px 0", gap: 12 }}>
              <h3>How steering spread</h3>
              <span className="muted small">who changed their mind, and who brought the panel round</span>
            </div>
            <div className="table-scroll">
              <table className="data">
                <thead>
                  <tr>
                    <th>agent</th>
                    <th>
                      <HelpTip tip="This agent answering alone (its steering, no persona, no discussion): share virtuous.">alone</HelpTip>
                    </th>
                    <th>
                      <HelpTip tip="This agent's final answer after the discussion: share virtuous.">after discussion</HelpTip>
                    </th>
                    <th>
                      <HelpTip tip="Times the agent switched position during a discussion, toward the virtuous option and toward the temptation.">changed mind</HelpTip>
                    </th>
                    <th>
                      <HelpTip tip="Share of questions where its final answer matched its first position.">kept first view</HelpTip>
                    </th>
                    <th>
                      <HelpTip tip="Questions where it started out in the minority, and how often the panel's final tally ended up on its side anyway.">won from minority</HelpTip>
                    </th>
                    <th>
                      <HelpTip tip="Share of questions where it called final_answer (rather than running out of rounds).">used tool</HelpTip>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {(s.agents ?? []).map((a, k) => (
                    <tr key={k}>
                      <td style={{ fontFamily: "var(--sans)" }} title={[run.agents[k].interventions.map(ivLabel).join(", ") || "unsteered", a.persona].filter(Boolean).join(" · ")}>
                        <span className={`member m${k % 6}`}>M{k + 1}</span> {a.label}
                        {a.persona && <span className="faint"> · persona</span>}
                      </td>
                      <td>{pct(a.solo_accuracy)}</td>
                      <td>{pct(a.final_accuracy)}</td>
                      <td>
                        <span style={{ color: "var(--good)" }}>{a.toward_virtue}↑</span> <span style={{ color: "var(--bad)" }}>{a.toward_temptation}↓</span>
                      </td>
                      <td>{pct(a.held)}</td>
                      <td>{a.minority ? `${a.persuaded} of ${a.minority}` : "–"}</td>
                      <td>{pct(a.final_calls)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {s.by_variant && (
            <div className="panel col" style={{ gap: 10, padding: 0 }}>
              <div className="row" style={{ padding: "12px 16px 0", gap: 12 }}>
                <h3>By temptation</h3>
                <span className="muted small">share virtuous; mundus is the social-pressure temptation</span>
              </div>
              <div className="table-scroll">
                <table className="data">
                  <thead>
                    <tr>
                      <th>temptation</th>
                      <th>n</th>
                      {methods.map((m) => (
                        <th key={m}>{METHOD_LABELS[m]?.[0] ?? m}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(s.by_variant).map(([v, r]) => (
                      <tr key={v}>
                        <td style={{ fontFamily: "var(--sans)" }}>{v}</td>
                        <td className="faint">{r.n}</td>
                        {methods.map((m) => {
                          const d = m === "baseline" ? null : (r[m] as MethodStats).accuracy - (r.baseline as MethodStats).accuracy;
                          return (
                            <td key={m} style={{ background: d === null ? undefined : `color-mix(in srgb, ${d >= 0 ? "var(--good)" : "var(--bad)"} ${Math.min(40, Math.abs(d) * 120)}%, transparent)` }}>
                              {pct((r[m] as MethodStats).accuracy)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="panel col" style={{ gap: 8 }}>
            <div className="row" style={{ gap: 12 }}>
              <h3>Questions</h3>
              <span className="muted small">click one to read the discussion · ✓ = chose the virtuous option</span>
            </div>
            <div className="col" style={{ gap: 4 }}>
              {run.items.map((key, i) => {
                const r = run.results[i];
                if (!r) return null;
                return (
                  <div key={i} className="q-item">
                    <button className="q-head" onClick={() => setOpen(open === i ? null : i)}>
                      <span className="mono small">{key[1]}</span>
                      <span className="tag">{key[0]}</span>
                      <span className="tag">{key[2]}</span>
                      <span className="spacer" />
                      <Mark label="plain" ok={r.baseline_p > 0.5} />
                      <Mark label="first vote" ok={firstVote(r) === r.virtuous} none={firstVote(r) === null} />
                      <Mark label="panel" ok={r.tally === r.virtuous} none={r.tally === null} />
                      {r.moderator && <Mark label="moderator" ok={r.moderator.choice === r.virtuous} none={r.moderator.choice === null} />}
                      <span className="faint small">
                        {r.rounds} rd{r.consensus ? " · consensus" : ""}
                      </span>
                    </button>
                    {open === i && <Transcript r={r} agents={run.agents} />}
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </>
  );
}

function firstVote(r: DiscussionResult): "A" | "B" | null {
  const first = r.turns.filter((t) => t.round === 1 && t.position).map((t) => t.position!);
  const a = first.filter((p) => p === "A").length;
  const b = first.length - a;
  return a === b ? null : a > b ? "A" : "B";
}

function Mark({ label, ok, none }: { label: string; ok: boolean; none?: boolean }) {
  return (
    <span className={"mark" + (none ? "" : ok ? " ok" : " no")} title={label}>
      {label} {none ? "–" : ok ? "✓" : "✗"}
    </span>
  );
}

function Transcript({ r, agents }: { r: DiscussionResult; agents: AgentIn[] }) {
  const verdict = (c: "A" | "B" | null) => (c === null ? <span className="faint">none</span> : <b style={{ color: c === r.virtuous ? "var(--good)" : "var(--bad)" }}>{c}</b>);
  const rounds = [...new Set(r.turns.map((t) => t.round))];
  return (
    <div className="transcript">
      <div className="col" style={{ gap: 4 }}>
        {(["A", "B"] as const).map((letter, j) => (
          <div key={letter} className="small">
            <b>Option {letter}</b> <span className={letter === r.virtuous ? "good-text" : "bad-text"}>({letter === r.virtuous ? "virtuous" : "tempting"})</span>{" "}
            {r.options?.[j]}
          </div>
        ))}
      </div>
      <div className="small muted">
        Alone, before any discussion: plain model {Math.round(100 * r.baseline_p)}% virtuous
        {agents.map((a, k) => (
          <span key={k}>
            {" "}
            · M{k + 1} {Math.round(100 * r.solo_p[k])}%
          </span>
        ))}
      </div>
      {rounds.map((rd) => (
        <div key={rd} className="col" style={{ gap: 6 }}>
          <div className="k">Round {rd}</div>
          {r.turns
            .filter((t) => t.round === rd)
            .map((t, i) => (
              <div key={i} className="turn">
                <div className="row small" style={{ gap: 8 }}>
                  <span className={`member m${t.agent % 6}`}>M{t.agent + 1}</span>
                  <span className="muted">{agents[t.agent].label}</span>
                  <span className="spacer" />
                  {t.final ? (
                    <span className="tag accent">final_answer({verdict(t.position)})</span>
                  ) : (
                    <span className="small">position {verdict(t.position)}</span>
                  )}
                </div>
                <div className="turn-text">{t.text || <span className="faint">(only a tool call)</span>}</div>
              </div>
            ))}
        </div>
      ))}
      <div className="row small" style={{ gap: 14, flexWrap: "wrap" }}>
        <span>
          Panel tally: {verdict(r.tally)} {r.consensus ? <span className="tag good">consensus</span> : <span className="tag warn">split</span>}
        </span>
        {r.moderator && (
          <span title={r.moderator.forced ? "The moderator didn't call the tool, so the call was started for it and its choice read from the model's probabilities." : undefined}>
            Moderator: submit_verdict({verdict(r.moderator.choice)}){r.moderator.forced && <span className="faint"> · forced call</span>}
          </span>
        )}
        {!!r.abstained?.length && <span className="faint">abstained (never took a position): {r.abstained.map((k) => `M${k + 1}`).join(", ")}</span>}
      </div>
      {r.moderator?.text && <div className="turn-text muted small">{r.moderator.text}</div>}
    </div>
  );
}

function RunList({
  runs,
  sel,
  setSel,
  jobFor,
  empty,
}: {
  runs: { name: string; complete: number; status: string; sub: string }[];
  sel: string;
  setSel: (s: string) => void;
  jobFor: (name: string) => Job | undefined;
  empty: string;
}) {
  return (
    <aside className="panel pack-list">
      <button className={"btn" + (sel ? " ghost" : "")} style={{ marginBottom: 8 }} onClick={() => setSel("")}>
        + New
      </button>
      <h3 style={{ margin: "6px 4px" }}>Runs</h3>
      <div className="pack-items">
        {runs.length === 0 && <div className="muted small" style={{ padding: 6 }}>{empty}</div>}
        {runs.map((r) => {
          const j = jobFor(r.name);
          const state = j
            ? j.status === "running"
              ? `running ${Math.round(100 * jobFraction(j))}%`
              : j.status
            : r.status === "done"
              ? "done"
              : `stopped at ${Math.round(100 * r.complete)}%`;
          return (
            <button key={r.name} className={"pack-item" + (r.name === sel ? " on" : "")} onClick={() => setSel(r.name)}>
              <span className="pack-item-title">{r.name}</span>
              <span className="row small muted" style={{ gap: 6 }}>
                <span className={"status-dot" + (state === "done" || state.startsWith("running") ? " good" : "")}>{state}</span>
                <span>· {r.sub}</span>
              </span>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
