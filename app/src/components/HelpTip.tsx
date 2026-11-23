import { useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

// Hover/focus help bubble. Rendered in a portal with fixed positioning so scroll containers and
// overflow:hidden tables can't clip it; flips below the anchor when there's no room above.
export default function HelpTip({ tip, children }: { tip: ReactNode; children: ReactNode }) {
  const [at, setAt] = useState<{ x: number; y: number; below: boolean } | null>(null);
  const show = (el: HTMLElement) => {
    const r = el.getBoundingClientRect();
    const below = r.top < 140;
    const x = Math.min(Math.max(r.left + r.width / 2, 150), window.innerWidth - 150);
    setAt({ x, y: below ? r.bottom + 6 : r.top - 6, below });
  };
  return (
    <span
      className="help-anchor"
      tabIndex={0}
      onMouseEnter={(e) => show(e.currentTarget)}
      onMouseLeave={() => setAt(null)}
      onFocus={(e) => show(e.currentTarget)}
      onBlur={() => setAt(null)}
    >
      {children}
      {at &&
        createPortal(
          <div className={`help-tip${at.below ? " below" : ""}`} role="tooltip" style={{ left: at.x, top: at.y }}>
            {tip}
          </div>,
          document.body,
        )}
    </span>
  );
}
