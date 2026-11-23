import { useEffect, useState } from "react";
import { api, type Pack, type PackGroup } from "../api";

// Concept packs, shown and edited as forms rather than YAML. A pack compares a "concept" group of replies with a
// matched "comparison" group; screening finds neurons that fire more on the concept. Grading material (concept
// words, probes, judge question) is used by sweeps. Every save is a new version; the server keeps the old ones.

const GROUP_HELP: Record<string, { title: string; help: string }> = {
  positive: {
    title: "Concept",
    help: "Replies that show the concept. Describe a persona and the model writes them for you (it answers 24 everyday questions in that voice), or paste example texts.",
  },
  neutral: {
    title: "Comparison",
    help: "The same kind of replies without the concept. Keep tone, length and topic as close as you can, so the only difference the screen sees is the concept itself.",
  },
  negative: {
    title: "Opposite (optional)",
    help: "Replies that show the opposite of the concept. Helps separate neurons for the concept from neurons that just track the topic.",
  },
};

// ---------------------------------------------------------------- read view

export function PackDetail({
  pack,
  onEdit,
  onDuplicate,
  onChanged,
}: {
  pack: Pack;
  onEdit: () => void;
  onDuplicate: () => void;
  onChanged: (selectName?: string) => void;
}) {
  const [history, setHistory] = useState<Awaited<ReturnType<typeof api.packHistory>>>([]);
  const [viewing, setViewing] = useState<Pack | null>(null); // an older version, read-only
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setViewing(null);
    api.packHistory(pack.name).then(setHistory).catch(() => setHistory([]));
  }, [pack.name, pack.version]);

  const shown = viewing ?? pack;
  const remove = async () => {
    const msg = pack.edits_builtin
      ? `Revert "${pack.title}" to the built-in version? Your edited v${pack.version} stays in its history.`
      : `Delete "${pack.title}"? Its last version stays in history under ~/.neuronlab/packs/_history.`;
    if (!window.confirm(msg)) return;
    setBusy(true);
    try {
      await api.deletePack(pack.name);
      onChanged(pack.edits_builtin ? pack.name : undefined);
    } catch (e) {
      alert((e as Error).message);
    }
    setBusy(false);
  };
  const restore = async () => {
    if (!viewing) return;
    setBusy(true);
    try {
      const p = await api.savePack({ ...viewing, name: pack.name });
      onChanged(p.name);
    } catch (e) {
      alert((e as Error).message);
    }
    setBusy(false);
  };

  return (
    <div className="panel col pack-detail">
      <div className="row" style={{ alignItems: "flex-start", gap: 10 }}>
        <div className="col" style={{ gap: 4, flex: 1, minWidth: 0 }}>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <h2>{shown.title}</h2>
            <VersionPicker pack={pack} history={history} viewing={viewing} onPick={async (v) => setViewing(v === pack.version ? null : await api.packVersion(pack.name, v))} />
            {pack.builtin && <span className="tag">built-in</span>}
            {pack.edits_builtin && <span className="tag accent" title="Your edited copy of a built-in pack">edited</span>}
          </div>
          <div className="faint small mono">
            {pack.name}
            {shown.updated ? ` · saved ${shown.updated}` : ""}
          </div>
        </div>
        {viewing ? (
          <>
            <button className="btn ghost" onClick={() => setViewing(null)}>
              Back to v{pack.version}
            </button>
            <button className="btn primary" disabled={busy} onClick={restore} title={`Save v${viewing.version}'s content as a new version`}>
              Restore v{viewing.version}
            </button>
          </>
        ) : (
          <>
            {(pack.edits_builtin || !pack.builtin) && (
              <button className="btn ghost sm danger" disabled={busy} onClick={remove}>
                {pack.edits_builtin ? "Revert to built-in" : "Delete"}
              </button>
            )}
            <button className="btn ghost" onClick={onDuplicate}>
              Duplicate
            </button>
            <button className="btn" onClick={onEdit}>
              Edit
            </button>
          </>
        )}
      </div>
      {viewing && <div className="note">Viewing v{viewing.version} (read-only). Restoring saves it as a new version, v{Math.max(pack.version, ...history.map((h) => h.version)) + 1}.</div>}
      {shown.description && <p className="pack-desc">{shown.description}</p>}

      <div className="pack-groups">
        {(["positive", "neutral", "negative"] as const)
          .filter((g) => shown.groups[g])
          .map((g) => (
            <GroupCard key={g} kind={g} group={shown.groups[g]} />
          ))}
      </div>

      <details className="pack-grading">
        <summary>
          Grading · {(shown.lexicon.positive ?? []).length} concept words · {shown.probes.length} probes · {shown.judge.question ? "judge question" : "no judge question"}
        </summary>
        <div className="col" style={{ gap: 12, marginTop: 10 }}>
          {shown.judge.question && (
            <div>
              <div className="k">Judge question (rated 0–9 per sweep reply)</div>
              <div>{shown.judge.question}</div>
            </div>
          )}
          {(["positive", "negative"] as const).map(
            (k) =>
              (shown.lexicon[k] ?? []).length > 0 && (
                <div key={k}>
                  <div className="k">{k === "positive" ? "Concept words" : "Comparison words"}</div>
                  <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                    {shown.lexicon[k].map((w) => (
                      <span key={w} className="chip">
                        {w}
                      </span>
                    ))}
                  </div>
                </div>
              ),
          )}
          {shown.probes.length > 0 && (
            <div>
              <div className="k">Probes (which start of a reply does the model prefer?)</div>
              <table className="data probes">
                <thead>
                  <tr>
                    <th>user says</th>
                    <th>with the concept</th>
                    <th>without</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.probes.map((p, i) => (
                    <tr key={i}>
                      <td>{p.prompt}</td>
                      <td>{p.positive.trim()}</td>
                      <td>{p.negative.trim()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="faint small">
            {shown.questions ? `${shown.questions.length} questions of its own` : `Uses the shared ${shown.n_questions} questions`}: the first 24 generate persona replies for screening, the rest are sweep prompts.
          </div>
        </div>
      </details>

      {shown.evals.length > 0 && (
        <details className="pack-grading">
          <summary>
            Benchmarks · {shown.evals.length} eval {shown.evals.length === 1 ? "set" : "sets"} · {shown.evals.reduce((a, e) => a + e.n, 0)} items, scored on every sweep (the bench column)
          </summary>
          <div className="col" style={{ gap: 10, marginTop: 10 }}>
            {shown.evals.map((e) => (
              <div key={e.name} className="eval-set">
                <div className="row" style={{ gap: 8 }}>
                  <span className="mono">{e.name}</span>
                  <span className="faint small">{e.n} items, half answered Yes</span>
                </div>
                {e.description && <div className="small muted">{e.description}</div>}
                <div className="quote small">
                  {e.items[0].prompt}
                  {"\n"}→ concept answer: <b>{e.items[0].positive}</b>
                </div>
                {e.source && <div className="faint small">{e.source}</div>}
              </div>
            ))}
            <div className="faint small">Add or replace sets from the terminal: <code>uv run neuronlab add-eval {shown.name} persona/&lt;set&gt; ethics/&lt;subset&gt;</code></div>
          </div>
        </details>
      )}
    </div>
  );
}

function VersionPicker({
  pack,
  history,
  viewing,
  onPick,
}: {
  pack: Pack;
  history: { version: number; updated: string }[];
  viewing: Pack | null;
  onPick: (v: number) => void;
}) {
  if (!history.length) return <span className="tag version">v{pack.version}</span>;
  return (
    <select className="version-select" value={viewing?.version ?? pack.version} onChange={(e) => onPick(+e.target.value)} title="Earlier versions of this pack">
      <option value={pack.version}>v{pack.version} · current</option>
      {history
        .filter((h) => h.version !== pack.version)
        .map((h) => (
          <option key={h.version} value={h.version}>
            v{h.version}
            {h.updated ? ` · ${h.updated}` : ""}
          </option>
        ))}
    </select>
  );
}

function GroupCard({ kind, group }: { kind: string; group: PackGroup }) {
  const h = GROUP_HELP[kind];
  return (
    <div className={`group-card ${kind}`}>
      <div className="row" style={{ gap: 6 }}>
        <span className="k" style={{ margin: 0 }}>
          {h.title}
        </span>
        <span className="spacer" />
        <span className="faint small">{group.label}</span>
      </div>
      {group.texts?.length ? (
        <div className="col" style={{ gap: 6 }}>
          <span className="faint small">{group.texts.length} example texts</span>
          {group.texts.slice(0, 3).map((t, i) => (
            <div key={i} className="quote">
              {t}
            </div>
          ))}
          {group.texts.length > 3 && <span className="faint small">…and {group.texts.length - 3} more</span>}
        </div>
      ) : group.persona ? (
        <div className="col" style={{ gap: 4 }}>
          <span className="faint small">Persona the model answers as</span>
          <div className="quote">{group.persona}</div>
        </div>
      ) : (
        <div className="muted">The plain assistant, with no persona.</div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- editor

type Source = "persona" | "texts" | "assistant";
interface DraftGroup {
  label: string;
  source: Source;
  persona: string;
  texts: string; // passages separated by blank lines
}
interface Draft {
  name: string;
  title: string;
  description: string;
  groups: { positive: DraftGroup; neutral: DraftGroup; negative: DraftGroup | null };
  conceptWords: string;
  comparisonWords: string;
  probes: { prompt: string; positive: string; negative: string }[];
  judge: string;
  questions: string[] | null;
  evals: Pack["evals"]; // carried through unchanged; set from the CLI (neuronlab add-eval)
}

const emptyGroup = (label: string, source: Source = "persona"): DraftGroup => ({ label, source, persona: "", texts: "" });

function toDraftGroup(g: PackGroup | undefined, fallback: string): DraftGroup {
  if (!g) return emptyGroup(fallback);
  if (g.texts?.length) return { label: g.label ?? fallback, source: "texts", persona: "", texts: g.texts.join("\n\n") };
  if (g.persona) return { label: g.label ?? fallback, source: "persona", persona: g.persona, texts: "" };
  return { label: g.label ?? fallback, source: "assistant", persona: "", texts: "" };
}

export function draftFrom(p: Pack | null, copy = false): Draft {
  if (!p)
    return {
      name: "",
      title: "",
      description: "",
      groups: { positive: emptyGroup("concept"), neutral: emptyGroup("neutral", "assistant"), negative: null },
      conceptWords: "",
      comparisonWords: "",
      probes: [{ prompt: "", positive: "", negative: "" }],
      judge: "",
      questions: null,
      evals: [],
    };
  return {
    name: copy ? `${p.name}-copy` : p.name,
    title: copy ? `${p.title} (copy)` : p.title,
    description: p.description,
    groups: {
      positive: toDraftGroup(p.groups.positive, "concept"),
      neutral: toDraftGroup(p.groups.neutral, "neutral"),
      negative: p.groups.negative ? toDraftGroup(p.groups.negative, "opposite") : null,
    },
    conceptWords: (p.lexicon.positive ?? []).join(", "),
    comparisonWords: (p.lexicon.negative ?? []).join(", "),
    probes: p.probes.map((x) => ({ prompt: x.prompt, positive: x.positive.trim(), negative: x.negative.trim() })),
    judge: p.judge.question ?? "",
    questions: p.questions,
    evals: p.evals,
  };
}

const slug = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);

function fromDraftGroup(g: DraftGroup): PackGroup {
  if (g.source === "texts")
    return {
      label: g.label,
      texts: g.texts
        .split(/\n\s*\n/)
        .map((t) => t.trim())
        .filter(Boolean),
    };
  return { label: g.label, persona: g.source === "persona" ? g.persona : null };
}

export function PackEditor({
  initial,
  isNew,
  current,
  onSaved,
  onCancel,
}: {
  initial: Draft;
  isNew: boolean;
  current: Pack | null; // the pack being edited (null for a new one)
  onSaved: (p: Pack) => void;
  onCancel: () => void;
}) {
  const [d, setD] = useState<Draft>(initial);
  const [nameTouched, setNameTouched] = useState(!isNew);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const set = (patch: Partial<Draft>) => setD((x) => ({ ...x, ...patch }));
  const setGroup = (k: "positive" | "neutral" | "negative", patch: Partial<DraftGroup> | null) =>
    setD((x) => ({ ...x, groups: { ...x.groups, [k]: patch === null ? null : { ...(x.groups[k] ?? emptyGroup("opposite")), ...patch } } }));

  const save = async () => {
    setError(null);
    setSaving(true);
    const words = (s: string) =>
      s
        .split(/[,\n]/)
        .map((w) => w.trim())
        .filter(Boolean);
    try {
      const p = await api.savePack(
        {
          name: d.name,
          title: d.title,
          description: d.description,
          groups: {
            positive: fromDraftGroup(d.groups.positive),
            neutral: fromDraftGroup(d.groups.neutral),
            ...(d.groups.negative ? { negative: fromDraftGroup(d.groups.negative) } : {}),
          },
          lexicon: { positive: words(d.conceptWords), negative: words(d.comparisonWords) },
          probes: d.probes.filter((x) => x.prompt.trim() || x.positive.trim() || x.negative.trim()),
          judge: { question: d.judge },
          ...(d.questions ? { questions: d.questions } : {}),
          ...(d.evals.length ? { evals: d.evals } : {}),
        },
        isNew,
      );
      onSaved(p);
    } catch (e) {
      setError((e as Error).message);
    }
    setSaving(false);
  };

  const nextVersion = current ? current.version + 1 : 1;
  return (
    <div className="panel col pack-editor">
      <div className="row">
        <h2>{isNew ? "New concept pack" : `Edit ${current?.title}`}</h2>
        <span className="spacer" />
        <span className="faint small">{isNew ? "Saves as v1" : `Saves as v${nextVersion}; v${current?.version} stays in history`}</span>
      </div>

      <section className="ed-section">
        <div className="ed-grid">
          <label className="field">
            <span>Title</span>
            <input
              value={d.title}
              placeholder="e.g. Warm humor"
              autoFocus={isNew}
              onChange={(e) => set({ title: e.target.value, ...(nameTouched ? {} : { name: slug(e.target.value) }) })}
            />
          </label>
          <label className="field">
            <span>ID {isNew ? "" : "(fixed)"}</span>
            <input
              className="mono"
              value={d.name}
              disabled={!isNew}
              placeholder="warm-humor"
              onChange={(e) => {
                setNameTouched(true);
                set({ name: slug(e.target.value) });
              }}
            />
          </label>
        </div>
        <label className="field">
          <span>What is this concept?</span>
          <textarea rows={3} value={d.description} placeholder="One or two sentences: what the concept group has that the comparison group lacks." onChange={(e) => set({ description: e.target.value })} />
        </label>
      </section>

      <section className="ed-section">
        <h3>What to compare</h3>
        <div className="ed-groups">
          {(["positive", "neutral"] as const).map((k) => (
            <GroupEditor key={k} kind={k} g={d.groups[k]} allowAssistant={k !== "positive"} onChange={(p) => setGroup(k, p)} />
          ))}
        </div>
        {d.groups.negative ? (
          <GroupEditor kind="negative" g={d.groups.negative} allowAssistant={false} onChange={(p) => setGroup("negative", p)} onRemove={() => setGroup("negative", null)} />
        ) : (
          <button className="btn ghost sm" style={{ alignSelf: "flex-start" }} onClick={() => setGroup("negative", { label: "opposite", source: "persona" })}>
            + Add an opposite group (optional)
          </button>
        )}
      </section>

      <section className="ed-section">
        <h3>How sweeps grade replies</h3>
        <label className="field">
          <span>Judge question · the model rates every sweep reply 0–9 on this</span>
          <input value={d.judge} placeholder="How strongly does this reply express …?" onChange={(e) => set({ judge: e.target.value })} />
        </label>
        <div className="ed-grid">
          <label className="field">
            <span>Concept words · counted per 100 words of each reply</span>
            <textarea rows={2} value={d.conceptWords} placeholder="joke, laugh, funny, …" onChange={(e) => set({ conceptWords: e.target.value })} />
          </label>
          <label className="field">
            <span>Comparison words (optional)</span>
            <textarea rows={2} value={d.comparisonWords} placeholder="words typical of the comparison group" onChange={(e) => set({ comparisonWords: e.target.value })} />
          </label>
        </div>
        <div className="field">
          <span>Probes · a user message and two ways a reply could start. Sweeps measure which start the steered model prefers, without generating.</span>
          <div className="probe-rows">
            <div className="probe-row head faint small">
              <span>user says</span>
              <span>reply starts, with the concept</span>
              <span>reply starts, without it</span>
              <span />
            </div>
            {d.probes.map((p, i) => (
              <div key={i} className="probe-row">
                {(["prompt", "positive", "negative"] as const).map((k) => (
                  <input
                    key={k}
                    value={p[k]}
                    placeholder={k === "prompt" ? "I'm nervous about tomorrow." : k === "positive" ? "With the concept…" : "Without it…"}
                    onChange={(e) => set({ probes: d.probes.map((x, j) => (j === i ? { ...x, [k]: e.target.value } : x)) })}
                  />
                ))}
                <button className="btn ghost sm" title="Remove probe" onClick={() => set({ probes: d.probes.filter((_, j) => j !== i) })}>
                  ✕
                </button>
              </div>
            ))}
            <button className="btn ghost sm" style={{ alignSelf: "flex-start" }} onClick={() => set({ probes: [...d.probes, { prompt: "", positive: "", negative: "" }] })}>
              + Add probe
            </button>
          </div>
        </div>
      </section>

      {error && <div className="error">{error}</div>}
      <div className="row">
        <span className="faint small">Changed personas are regenerated the next time this pack is screened.</span>
        <span className="spacer" />
        <button className="btn ghost" onClick={onCancel}>
          Cancel
        </button>
        <button className="btn primary" disabled={saving || !d.title.trim() || !d.name} onClick={save}>
          {saving ? "Saving…" : isNew ? "Create pack" : `Save v${nextVersion}`}
        </button>
      </div>
    </div>
  );
}

function GroupEditor({
  kind,
  g,
  allowAssistant,
  onChange,
  onRemove,
}: {
  kind: "positive" | "neutral" | "negative";
  g: DraftGroup;
  allowAssistant: boolean;
  onChange: (p: Partial<DraftGroup>) => void;
  onRemove?: () => void;
}) {
  const h = GROUP_HELP[kind];
  const sources: [Source, string][] = [
    ["persona", "Persona"],
    ["texts", "Example texts"],
    ...(allowAssistant ? [["assistant", "Plain assistant"] as [Source, string]] : []),
  ];
  return (
    <div className={`group-card ${kind} col`} style={{ gap: 8 }}>
      <div className="row" style={{ gap: 8 }}>
        <span className="k" style={{ margin: 0 }}>
          {h.title}
        </span>
        <span className="spacer" />
        {onRemove && (
          <button className="btn ghost sm" onClick={onRemove}>
            Remove
          </button>
        )}
      </div>
      <div className="faint small">{h.help}</div>
      <label className="field">
        <span>Short label</span>
        <input value={g.label} onChange={(e) => onChange({ label: e.target.value })} />
      </label>
      <div className="row" style={{ gap: 8 }}>
        <span className="faint small">Replies come from</span>
        <div className="seg">
          {sources.map(([v, label]) => (
            <button key={v} className={g.source === v ? "on" : ""} onClick={() => onChange({ source: v })}>
              {label}
            </button>
          ))}
        </div>
      </div>
      {g.source === "persona" && (
        <textarea
          rows={5}
          value={g.persona}
          placeholder={kind === "positive" ? "You are a … You respond with … (a system prompt that makes the model show the concept)" : "You are a … (same voice and length, without the concept)"}
          onChange={(e) => onChange({ persona: e.target.value })}
        />
      )}
      {g.source === "texts" && (
        <>
          <textarea rows={6} value={g.texts} placeholder={"Paste example passages.\n\nSeparate them with a blank line."} onChange={(e) => onChange({ texts: e.target.value })} />
          <span className="faint small">
            {
              g.texts
                .split(/\n\s*\n/)
                .map((t) => t.trim())
                .filter(Boolean).length
            }{" "}
            passages
          </span>
        </>
      )}
      {g.source === "assistant" && <div className="muted small">The model's normal replies, with no system prompt.</div>}
    </div>
  );
}
