// Light / dark theme. The preference ("system" follows macOS) is stored per machine; CSS does the rest
// through tokens on :root. Canvas-drawn views read tokens with cssVar() and redraw when useTheme() changes.
import { useEffect, useState } from "react";

export type ThemePref = "system" | "light" | "dark";
export type Theme = "light" | "dark";

const KEY = "neuronlab.theme";
const media = window.matchMedia("(prefers-color-scheme: dark)");

export function getPref(): ThemePref {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "light" || v === "dark" || v === "system") return v;
  } catch {}
  return "system";
}

export function resolve(pref: ThemePref): Theme {
  return pref === "system" ? (media.matches ? "dark" : "light") : pref;
}

export function setPref(pref: ThemePref) {
  try {
    localStorage.setItem(KEY, pref);
  } catch {}
  apply(pref);
}

function apply(pref: ThemePref) {
  const root = document.documentElement;
  if (pref === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", pref);
  window.dispatchEvent(new CustomEvent("themechange"));
}

apply(getPref());
media.addEventListener("change", () => getPref() === "system" && apply("system"));

export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Current preference and resolved theme; re-renders on any change. */
export function useTheme(): { pref: ThemePref; theme: Theme; setPref: (p: ThemePref) => void } {
  const [pref, setLocal] = useState(getPref);
  const [theme, setTheme] = useState(() => resolve(getPref()));
  useEffect(() => {
    const on = () => {
      setLocal(getPref());
      setTheme(resolve(getPref()));
    };
    window.addEventListener("themechange", on);
    return () => window.removeEventListener("themechange", on);
  }, []);
  return { pref, theme, setPref };
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.replace(/./g, "$&$&") : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
