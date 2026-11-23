import { useState } from "react";
import { api, ivLabel, type Intervention } from "../api";
import { useStore } from "../store";
import { runJob } from "../store";

export default function Recipes() {
  const { recipes, reloadRecipes, sendToSteer, openSweep } = useStore();
  const [selected, setSelected] = useState<string[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [ref, setRef] = useState("");
  const [note, setNote] = useState<{ text: string; bad?: boolean } | null>(null);

  const doImport = async () => {
    if (!ref.trim()) return;
    setNote(null);
    try {
      const r = await api.importRecipe(ref.trim());
      await reloadRecipes();
      setRef("");
      setNote({ text: `Imported "${r.title ?? r.name}" (${r.recipe_str ?? ""}).` });
    } catch (e) {
      setNote({ text: (e as Error).message, bad: true });
    }
  };

  const exportJson = async (name: string) => {
    try {
      const { recipe, missing_for_publish } = await api.exportRecipe(name);
      const url = URL.createObjectURL(new Blob([JSON.stringify(recipe, null, 2) + "\n"], { type: "application/json" }));
      const a = Object.assign(document.createElement("a"), { href: url, download: `${name}.json` });
      a.click();
      URL.revokeObjectURL(url);
      setNote(missing_for_publish.length ? { text: `Exported ${name}.json. To publish on neuronary.org it still needs: ${missing_for_publish.join(", ")}.` } : { text: `Exported ${name}.json.` });
    } catch (e) {
      setNote({ text: (e as Error).message, bad: true });
    }
  };

  const toggle = (name: string) => setSelected((s) => (s.includes(name) ? s.filter((x) => x !== name) : [...s, name]));
  const chosen = recipes.filter((r) => selected.includes(r.name));

  const combine = () => {
    const ivs: Intervention[] = chosen.flatMap((r) => r.interventions);
    sendToSteer(chosen.map((r) => r.title ?? r.name).join(" + "), ivs);
  };

  // Combo grid: baseline, each recipe alone, and all together — graded on the same prompts.
  const comboSweep = async () => {
    setBusy("Running combination sweep…");
    const arms = chosen.map((r) => ({ label: r.title ?? r.name, interventions: r.interventions }));
    arms.push({ label: chosen.map((r) => r.title ?? r.name).join(" + "), interventions: chosen.flatMap((r) => r.interventions) });
    try {
      const job = await runJob("sweep", { arms, n_prompts: 4, max_tokens: 80, name: `combo-${chosen.map((r) => r.name).join("+")}`.slice(0, 80) });
      openSweep(job.result.name);
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <div className="view-head">
        <div>
          <h1>Recipes</h1>
          <p>
            Saved stacks of neuron edits, stored as YAML in <code>~/.neuronlab/recipes</code> (built-ins ship with the repo). Select several to stack them into one
            column or to grade the combination against each part. Recipes use neuronary.org's format and dose units, so they import and export as-is.
          </p>
        </div>
        <div className="row">
          {busy && <span className="muted">{busy}</span>}
          <button className="btn" disabled={chosen.length < 2 || !!busy} onClick={comboSweep}>
            Grade combination
          </button>
          <button className="btn primary" disabled={!chosen.length} onClick={combine}>
            Steer with {chosen.length > 1 ? `${chosen.length} stacked` : "selected"}
          </button>
        </div>
      </div>
      <div className="panel row" style={{ marginBottom: 12, flexWrap: "wrap" }}>
        <span className="small muted">Import</span>
        <input
          style={{ flex: 1, minWidth: 260 }}
          placeholder="neuronary.org link or id, or a recipe like L14N8949+1.0 L13N7956-1.0"
          value={ref}
          onChange={(e) => setRef(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && doImport()}
        />
        <button className="btn" disabled={!ref.trim()} onClick={doImport}>
          Import
        </button>
        {note && <span className={"small " + (note.bad ? "error" : "muted")} style={{ flexBasis: "100%" }}>{note.text}</span>}
      </div>
      <div className="cards">
        {recipes.map((r) => (
          <div key={r.name} className={"card" + (selected.includes(r.name) ? " selected" : "") + (r.compatible === false ? " disabled" : "")}>
            <div className="row">
              <input type="checkbox" checked={selected.includes(r.name)} disabled={r.compatible === false} onChange={() => toggle(r.name)} />
              <h2 style={{ flex: 1 }}>{r.title ?? r.name}</h2>
              {r.verified && <span className="tag good">verified</span>}
              {r.builtin ? <span className="tag">built-in</span> : <span className="tag accent">yours</span>}
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
              {r.interventions.map((iv, i) => (
                <span key={i} className="chip">
                  {ivLabel(iv)}
                </span>
              ))}
            </div>
            {r.description && <p>{r.description}</p>}
            <div className="row small" style={{ flexWrap: "wrap" }}>
              {r.model && <span className="tag">{r.model}</span>}
              {(r.tags ?? []).map((t) => (
                <span key={t} className="tag">
                  {t}
                </span>
              ))}
              {r.compatible === false && <span className="tag warn">different model</span>}
              {!!r.examples?.length && <span className="tag">{r.examples.length} examples</span>}
            </div>
            <div className="row">
              {r.extra?.neuronary ? (
                <a href={r.extra.neuronary.url} target="_blank" rel="noreferrer" className="small">
                  neuronary{r.source?.author ? ` · ${r.source.author}` : ""} ↗
                </a>
              ) : (
                r.source?.url && (
                  <a href={r.source.url} target="_blank" rel="noreferrer" className="small">
                    {r.source.author ?? "source"} ↗
                  </a>
                )
              )}
              <div className="spacer" />
              <button className="btn ghost sm" title="Copy the compact form, e.g. L14N8949+1.0" onClick={() => navigator.clipboard.writeText(r.recipe_str ?? "")}>
                Copy
              </button>
              <button className="btn ghost sm" title="Download as a neuronary recipe file" onClick={() => exportJson(r.name)}>
                JSON
              </button>
              {!r.builtin && (
                <button
                  className="btn ghost sm danger"
                  onClick={async () => {
                    if (confirm(`Delete recipe ${r.name}?`)) {
                      await api.deleteRecipe(r.name);
                      reloadRecipes();
                    }
                  }}
                >
                  Delete
                </button>
              )}
              <button className="btn sm" disabled={r.compatible === false} onClick={() => sendToSteer(r.title ?? r.name, r.interventions)}>
                Steer →
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
