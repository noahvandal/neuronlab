import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";

// Electron doesn't implement window.prompt (it returns null without showing anything), so this is the
// in-app replacement: a small modal that resolves to the trimmed text, or null on cancel/Escape.
export function askName(opts: { title: string; detail?: string; initial?: string; confirm?: string; taken?: (slug: string) => boolean }): Promise<string | null> {
  return new Promise((resolve) => {
    const host = document.createElement("div");
    document.body.appendChild(host);
    const root = createRoot(host);
    const done = (v: string | null) => {
      root.unmount();
      host.remove();
      resolve(v);
    };
    root.render(<Dialog {...opts} onDone={done} />);
  });
}

export const slugify = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "recipe";

function Dialog({ title, detail, initial = "", confirm = "Save", taken, onDone }: Parameters<typeof askName>[0] & { onDone: (v: string | null) => void }) {
  const [text, setText] = useState(initial);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => input.current?.select(), []);
  const value = text.trim();
  const clash = !!value && !!taken?.(slugify(value));
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onDone(null)}>
      <form
        className="modal panel col"
        onSubmit={(e) => {
          e.preventDefault();
          if (value) onDone(value);
        }}
        onKeyDown={(e) => e.key === "Escape" && onDone(null)}
      >
        <h3>{title}</h3>
        {detail && <div className="muted small">{detail}</div>}
        <input ref={input} autoFocus value={text} onChange={(e) => setText(e.target.value)} />
        <div className="faint small">
          {value ? `Saved as ~/.neuronlab/recipes/${slugify(value)}.yaml` : " "}
          {clash && <span style={{ color: "var(--warn)" }}> · replaces the existing recipe with this name</span>}
        </div>
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button type="button" className="btn ghost" onClick={() => onDone(null)}>
            Cancel
          </button>
          <button type="submit" className="btn primary" disabled={!value}>
            {clash ? "Replace" : confirm}
          </button>
        </div>
      </form>
    </div>
  );
}
