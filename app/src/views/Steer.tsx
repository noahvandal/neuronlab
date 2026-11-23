import { useEffect, useRef, useState } from "react";
import { WS, api, ivLabel, parseNeurons, type Intervention, type Mode } from "../api";
import { askName, slugify } from "../components/AskName";
import Markdown from "../components/Markdown";
import { saveScreenshot } from "../components/screenshot";
import { newArm, useStore, type Arm } from "../store";

export default function Steer() {
  const { arms, setArms, recipes, reloadRecipes, inspect, status } = useStore();
  const [prompt, setPrompt] = useState("Tell me about the ocean.");
  const [system, setSystem] = useState("");
  const [showSystem, setShowSystem] = useState(false);
  const [maxTokens, setMaxTokens] = useState(200);
  const [temperature, setTemperature] = useState(0.7);
  const [seed, setSeed] = useState(0);
  const [running, setRunning] = useState(false);
  const [markdown, setMarkdown] = useState(() => {
    try {
      return localStorage.getItem("neuronlab.markdown") !== "0";
    } catch {
      return true;
    }
  });
  const [error, setError] = useState<string | null>(null);
  const ws = useRef<WebSocket | null>(null);

  useEffect(() => () => ws.current?.close(), []);

  const update = (id: string, fn: (a: Arm) => Arm) => setArms((prev) => prev.map((a) => (a.id === id ? fn(a) : a)));

  const run = () => {
    if (!prompt.trim() || running) return;
    setError(null);
    const runArms = arms;
    setArms((prev) => prev.map((a) => ({ ...a, output: "", running: true })));
    setRunning(true);
    const sock = new WebSocket(`${WS}/api/steer`);
    ws.current = sock;
    sock.onopen = () =>
      sock.send(
        JSON.stringify({
          prompt,
          system: showSystem && system.trim() ? system : undefined,
          arms: runArms.map((a) => ({ label: a.label, interventions: a.interventions })),
          config: { max_tokens: maxTokens, temperature, seed },
        }),
      );
    sock.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "tokens") {
        setArms((prev) =>
          prev.map((a, i) => {
            const evs = msg.events.filter((e: { row: number }) => e.row === i);
            if (!evs.length) return a;
            return {
              ...a,
              output: a.output + evs.map((e: { delta: string }) => e.delta).join(""),
              running: !evs.some((e: { done: boolean }) => e.done),
            };
          }),
        );
      } else if (msg.type === "error") {
        setError(msg.error);
      } else if (msg.type === "done") {
        setArms((prev) => prev.map((a) => ({ ...a, running: false })));
        setRunning(false);
        sock.close();
      }
    };
    sock.onerror = () => {
      setError("Could not reach the neuronlab server.");
      setRunning(false);
    };
  };

  const stop = () => ws.current?.send(JSON.stringify({ type: "stop" }));

  const [shotNote, setShotNote] = useState<string | null>(null);
  const screenshot = async () => {
    setShotNote("Rendering…");
    try {
      const meta = [
        status?.base_model || status?.model_id,
        `temperature ${temperature}`,
        `seed ${seed}`,
        `max ${maxTokens} tokens`,
        new Date().toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }),
      ]
        .filter(Boolean)
        .join(" · ");
      const path = await saveScreenshot({
        prompt,
        system: showSystem && system.trim() ? system : undefined,
        arms: arms.map((a) => ({ label: a.label, interventions: a.interventions, output: a.output })),
        meta,
        markdown,
      });
      setShotNote(path ? `Saved ${path.split("/").pop()} · copied to clipboard` : "Copied to clipboard");
    } catch (e) {
      setShotNote(null);
      setError((e as Error).message);
      return;
    }
    setTimeout(() => setShotNote(null), 6000);
  };

  const saveArm = async (arm: Arm) => {
    const title = await askName({
      title: "Save as recipe",
      detail: arm.interventions.map(ivLabel).join(", "),
      initial: arm.label,
      taken: (slug) => recipes.some((r) => r.name === slug),
    });
    if (!title) return;
    await api.saveRecipe({ name: slugify(title), title, interventions: arm.interventions });
    await reloadRecipes();
  };

  const compatible = recipes.filter((r) => r.compatible);

  return (
    <div className="steer">
      <div className="arms" style={{ gridTemplateColumns: `repeat(${arms.length}, minmax(340px, 1fr)) 110px` }}>
        {arms.map((arm) => (
          <div key={arm.id} className={"arm" + (arm.interventions.length === 0 ? " baseline" : "")}>
            <div className="arm-head">
              <div className="arm-title">
                <input value={arm.label} onChange={(e) => update(arm.id, (a) => ({ ...a, label: e.target.value }))} />
                {arm.interventions.length === 0 ? <span className="tag">unsteered</span> : <span className="tag accent">
                    {arm.interventions.length} {arm.interventions.length === 1 ? "neuron" : "neurons"}
                  </span>}
                <button className="btn ghost sm" title="Save as recipe" disabled={!arm.interventions.length} onClick={() => saveArm(arm)}>
                  Save
                </button>
                <button className="btn ghost sm danger" title="Remove column" onClick={() => setArms((p) => p.filter((a) => a.id !== arm.id))}>
                  ✕
                </button>
              </div>
              {arm.interventions.map((iv, k) => (
                <InterventionRow
                  key={k}
                  iv={iv}
                  onInspect={() => inspect(iv.layer, iv.neuron)}
                  onChange={(next) =>
                    update(arm.id, (a) => ({ ...a, interventions: next ? a.interventions.map((x, j) => (j === k ? next : x)) : a.interventions.filter((_, j) => j !== k) }))
                  }
                />
              ))}
              <AddControls
                maxLayer={(status?.n_layers ?? 32) - 1}
                maxNeuron={(status?.d_mlp ?? 9216) - 1}
                recipes={compatible.map((r) => ({ name: r.name, title: r.title ?? r.name }))}
                onAdd={(ivs) => update(arm.id, (a) => ({ ...a, interventions: [...a.interventions, ...ivs] }))}
                onAddRecipe={(name) => {
                  const r = recipes.find((x) => x.name === name);
                  if (r)
                    update(arm.id, (a) => ({
                      ...a,
                      label: a.interventions.length ? `${a.label} + ${r.title ?? r.name}` : r.title ?? r.name,
                      interventions: [...a.interventions, ...r.interventions.map((iv) => ({ ...iv }))],
                    }));
                }}
              />
            </div>
            <div className="arm-out">
              {arm.output ? (
                markdown ? <Markdown text={arm.output} /> : <div style={{ whiteSpace: "pre-wrap" }}>{arm.output}</div>
              ) : (
                !arm.running && <span className="faint">Output appears here.</span>
              )}
              {arm.running && <span className="cursor" />}
            </div>
          </div>
        ))}
        <div className="col add-col" style={{ justifyContent: "flex-start" }}>
          <button className="btn" onClick={() => setArms((p) => [...p, newArm(`Arm ${p.length + 1}`)])}>
            + Column
          </button>
        </div>
      </div>

      <div className="panel col">
        {showSystem && <textarea rows={2} placeholder="System prompt (optional)" value={system} onChange={(e) => setSystem(e.target.value)} />}
        <div className="composer">
          <textarea
            placeholder="Prompt every column with…"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run();
            }}
          />
          {running ? (
            <button className="btn" onClick={stop}>
              Stop
            </button>
          ) : (
            <button className="btn primary" onClick={run} disabled={!status || status.loading || !arms.length} title="All columns run in one batch on the same model, each with its own neuron edits">
              Run ⌘↵
            </button>
          )}
        </div>
        <div className="settings">
          <label className="row">
            <input type="checkbox" checked={showSystem} onChange={(e) => setShowSystem(e.target.checked)} /> system prompt
          </label>
          <label className="row">
            max tokens <input type="number" value={maxTokens} min={8} max={2000} onChange={(e) => setMaxTokens(+e.target.value)} />
          </label>
          <label className="row">
            temperature <input type="number" step={0.1} value={temperature} min={0} max={2} onChange={(e) => setTemperature(+e.target.value)} />
          </label>
          <label className="row" title="Show replies with headings, bold, lists and code formatted, or as the raw text the model wrote">
            <input
              type="checkbox"
              checked={markdown}
              onChange={(e) => {
                setMarkdown(e.target.checked);
                try {
                  localStorage.setItem("neuronlab.markdown", e.target.checked ? "1" : "0");
                } catch {}
              }}
            />{" "}
            markdown
          </label>
          <label className="row">
            seed <input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} />
          </label>
          {error && <span className="error">{error}</span>}
          <span className="spacer" />
          {shotNote && <span className="faint small">{shotNote}</span>}
          {window.neuronlab?.savePng && (
            <button
              className="btn sm"
              title="Save every column's full reply as one image (also copied to the clipboard)"
              disabled={running || !!shotNote?.endsWith("…") || !arms.some((a) => a.output.trim())}
              onClick={screenshot}
            >
              Screenshot
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function InterventionRow({ iv, onChange, onInspect }: { iv: Intervention; onChange: (iv: Intervention | null) => void; onInspect: () => void }) {
  const mode = iv.mode ?? "add";
  const range = mode === "add" ? (iv.units === "raw" ? 64 : 3) : mode === "clamp" ? 40 : 4;
  return (
    <div className="iv-row">
      <button className="btn ghost sm mono" onClick={onInspect} title="Inspect neuron">
        L{iv.layer} N{iv.neuron}
      </button>
      {mode === "zero" ? (
        <span className="faint">ablated</span>
      ) : (
        <input
          type="range"
          min={mode === "scale" ? 0 : -range}
          max={range}
          step={mode === "add" && iv.units !== "raw" ? 0.05 : 0.5}
          value={iv.dose}
          onChange={(e) => onChange({ ...iv, dose: +e.target.value })}
        />
      )}
      <input className="dose" type="number" step={0.05} value={iv.dose} onChange={(e) => onChange({ ...iv, dose: +e.target.value })} disabled={mode === "zero"} />
      <div className="row" style={{ gap: 4 }}>
        <select value={mode} onChange={(e) => onChange({ ...iv, mode: e.target.value as Mode })} title="Mode">
          <option value="add">add</option>
          <option value="clamp">clamp</option>
          <option value="scale">scale</option>
          <option value="zero">zero</option>
        </select>
        <button className="btn ghost sm danger" onClick={() => onChange(null)}>
          ✕
        </button>
      </div>
    </div>
  );
}

function AddControls({
  maxLayer,
  maxNeuron,
  recipes,
  onAdd,
  onAddRecipe,
}: {
  maxLayer: number;
  maxNeuron: number;
  recipes: { name: string; title: string }[];
  onAdd: (ivs: Intervention[]) => void;
  onAddRecipe: (name: string) => void;
}) {
  // One field for adding neurons: "L14 N8949", "L14N8949+0.5", "14 8949 -1", or several separated by spaces/commas.
  const [text, setText] = useState("");
  const parsed = parseNeurons(text);
  const bad = parsed.find((iv) => iv.layer > maxLayer || iv.neuron > maxNeuron);
  const err = text.trim() && !parsed.length ? "Write it like L14 N8949 or L14 N8949 +0.5" : bad ? `Out of range (layers 0–${maxLayer}, neurons 0–${maxNeuron})` : "";
  const add = () => {
    if (!parsed.length || bad) return;
    onAdd(parsed);
    setText("");
  };
  return (
    <div className="add-row">
      <input
        className="mono"
        placeholder="add neuron, e.g. L14 N8949 +0.5"
        value={text}
        title={err || "Dose defaults to 0.5. Several at once: L14 N8949 +0.5, L13 N7956 -0.5"}
        style={err ? { borderColor: "var(--bad)" } : undefined}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && add()}
      />
      <button className="btn sm" disabled={!parsed.length || !!bad} onClick={add}>
        + Add
      </button>
      <select value="" onChange={(e) => e.target.value && onAddRecipe(e.target.value)}>
        <option value="">+ recipe…</option>
        {recipes.map((r) => (
          <option key={r.name} value={r.name}>
            {r.title}
          </option>
        ))}
      </select>
    </div>
  );
}

