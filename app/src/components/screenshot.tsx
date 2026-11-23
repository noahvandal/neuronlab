import { renderToStaticMarkup } from "react-dom/server";
import { ivLabel, type Intervention } from "../api";
import { cssVar } from "../theme";
import Markdown from "./Markdown";

// Builds a standalone, nicely laid out page of a Steer run (prompt, settings, every column's full reply) and hands
// it to Electron to capture as one tall PNG. Uses the current theme's colors and the app's markdown styles.

export interface ShotArm {
  label: string;
  interventions: Intervention[];
  output: string;
}

const TOKENS = ["--bg", "--panel", "--panel-2", "--line", "--line-2", "--text", "--muted", "--faint", "--accent", "--on-accent", "--radius", "--sans", "--mono"];
const COL = 440;

export async function saveScreenshot(opts: { prompt: string; system?: string; arms: ShotArm[]; meta: string; markdown: boolean }): Promise<string | null> {
  const save = window.neuronlab?.savePng;
  if (!save) throw new Error("Screenshots need the desktop app.");
  const cols = Math.min(opts.arms.length, 3);
  const width = cols * COL + (cols - 1) * 16 + 64;
  const stamp = new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-");
  return save(page(opts, cols), width, `neuronlab-steer-${stamp}.png`);
}

function page({ prompt, system, arms, meta, markdown }: Parameters<typeof saveScreenshot>[0], cols: number): string {
  const vars = TOKENS.map((t) => `${t}:${cssVar(t)};`).join("");
  const mdRules = [...document.styleSheets]
    .flatMap((sh) => {
      try {
        return [...sh.cssRules];
      } catch {
        return [];
      }
    })
    .map((r) => r.cssText)
    .filter((t) => /^\.md\b/.test(t))
    .join("\n");
  const body = renderToStaticMarkup(
    <div className="shot">
      <header>
        <div className="brand">neuronlab</div>
        <div className="meta">{meta}</div>
      </header>
      {system && (
        <div className="prompt system">
          <div className="k">System</div>
          <div>{system}</div>
        </div>
      )}
      <div className="prompt">
        <div className="k">Prompt</div>
        <div>{prompt}</div>
      </div>
      <div className="grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
        {arms.map((a, i) => (
          <section key={i} className={a.interventions.length ? "card" : "card base"}>
            <div className="card-head">
              <h2>{a.label || `Column ${i + 1}`}</h2>
              <div className="chips">
                {a.interventions.length ? a.interventions.map((iv, k) => <span key={k} className="chip">{ivLabel(iv)}</span>) : <span className="chip plain">unsteered</span>}
              </div>
            </div>
            <div className="out">{a.output.trim() ? markdown ? <Markdown text={a.output} /> : <div style={{ whiteSpace: "pre-wrap" }}>{a.output}</div> : <span className="faint">(no output)</span>}</div>
          </section>
        ))}
      </div>
    </div>,
  );
  return `<!doctype html><html><head><meta charset="utf-8"><style>
:root{${vars}}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);font:13.5px/1.6 var(--sans);-webkit-font-smoothing:antialiased}
html{overflow:hidden}
.shot{padding:28px 32px 32px}
header{display:flex;align-items:baseline;gap:12px;margin-bottom:14px}
.brand{font-weight:650;font-size:15px}
.meta{color:var(--muted);font:12px var(--mono)}
.prompt{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:12px 14px;margin-bottom:12px;white-space:pre-wrap}
.k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
.grid{display:grid;gap:16px;align-items:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);overflow:hidden}
.card.base{border-style:dashed}
.card-head{padding:12px 14px 10px;border-bottom:1px solid var(--line)}
h2{margin:0 0 6px;font-size:14px;font-weight:650}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font:11.5px var(--mono);padding:2px 7px;border-radius:6px;background:var(--panel-2);border:1px solid var(--line-2)}
.chip.plain{color:var(--muted)}
.out{padding:12px 14px 14px}
.faint{color:var(--muted)}
${mdRules}
</style></head><body>${body}</body></html>`;
}
