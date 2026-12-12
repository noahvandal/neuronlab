// Electron main process: starts (or reuses) the Python API server, then opens the window.
const { app, BrowserWindow, ClipboardItem, clipboard, dialog, ipcMain, nativeTheme, screen, shell } = require("electron");
const { spawn } = require("node:child_process");
const path = require("node:path");

const PORT = Number(process.env.NEURONLAB_PORT || 8765);
// NEURONLAB_API: use a remote server (e.g. on a cloud GPU) instead of starting one here.
const REMOTE = (process.env.NEURONLAB_API || "").replace(/\/$/, "");
const API = REMOTE || `http://127.0.0.1:${PORT}`;
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const DEV_URL = process.env.VITE_DEV_URL || "http://localhost:5173";
const isDev = !app.isPackaged && process.env.NODE_ENV !== "production";
const ICON = path.join(__dirname, "..", "build", "icon.png");

let server = null;

async function serverUp() {
  try {
    const res = await fetch(`${API}/api/status`);
    return res.ok;
  } catch {
    return false;
  }
}

async function ensureServer() {
  if (await serverUp()) return; // reuse a server started from the terminal
  if (REMOTE) return; // a remote server may still be starting; the app shows its loading state
  const uv = process.env.NEURONLAB_UV || "uv";
  server = spawn(uv, ["run", "neuronlab", "serve", "--port", String(PORT)], {
    cwd: REPO_ROOT,
    env: { ...process.env, PATH: `${process.env.PATH}:${process.env.HOME}/.local/bin:/opt/homebrew/bin` },
    stdio: "inherit",
  });
  server.on("exit", (code) => console.log(`[neuronlab] server exited with ${code}`));
  for (let i = 0; i < 120; i++) {
    if (await serverUp()) return;
    await new Promise((r) => setTimeout(r, 500));
  }
}

async function createWindow() {
  // NEURONLAB_SNAPSHOT_SIZE=WxH overrides the window size (dev aid for layout checks).
  // Otherwise fit the screen's work area (inside the menu bar and Dock), so the bottom of the page is never hidden.
  const [w, h] = (process.env.NEURONLAB_SNAPSHOT_SIZE || "1480x940").split("x").map(Number);
  const area = screen.getPrimaryDisplay().workArea;
  const fit = !process.env.NEURONLAB_SNAPSHOT_SIZE;
  const win = new BrowserWindow({
    width: fit ? Math.min(w, area.width) : w,
    height: fit ? Math.min(h, area.height) : h,
    ...(fit ? { x: area.x + Math.max(0, Math.round((area.width - Math.min(w, area.width)) / 2)), y: area.y } : {}),
    minWidth: Math.min(1100, area.width),
    minHeight: Math.min(600, area.height),
    backgroundColor: nativeTheme.shouldUseDarkColors ? "#1d2128" : "#f6f6f3",
    icon: ICON,
    titleBarStyle: "hiddenInset",
    trafficLightPosition: { x: 14, y: 14 },
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
    },
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });
  const view = process.env.NEURONLAB_VIEW ? `#${process.env.NEURONLAB_VIEW}` : "";
  if (isDev) await win.loadURL(DEV_URL + view);
  else await win.loadFile(path.join(__dirname, "..", "dist", "index.html"), { hash: view.slice(1) });

  // Dev aid: NEURONLAB_SNAPSHOT=out.png saves a screenshot after NEURONLAB_SNAPSHOT_DELAY ms and quits.
  // NEURONLAB_SNAPSHOT_JS runs in the page first (e.g. to click a button).
  if (process.env.NEURONLAB_SNAPSHOT) {
    if (process.env.NEURONLAB_SNAPSHOT_JS) {
      setTimeout(() => win.webContents.executeJavaScript(process.env.NEURONLAB_SNAPSHOT_JS), 3000);
    }
    setTimeout(async () => {
      const img = await win.webContents.capturePage();
      require("node:fs").writeFileSync(process.env.NEURONLAB_SNAPSHOT, img.toPNG());
      app.quit();
    }, Number(process.env.NEURONLAB_SNAPSHOT_DELAY || 4000));
  }
}

// Screenshot export: lay the page out in a hidden window at the requested width, grow it to the content's full
// height, capture it at 2x zoom, then ask where to save. The image is also put on the clipboard. The page is static
// (built by the renderer from escaped markdown) and gets no preload or node access.
ipcMain.handle("save-png", async (event, { html, width, filename }) => {
  const parent = BrowserWindow.fromWebContents(event.sender);
  const SCALE = 2; // retina-sharp: lay out at `width` CSS px, zoomed 2x
  const w = Math.max(400, Math.min(Math.round(width), 2000)) * SCALE;
  const shot = new BrowserWindow({
    show: false,
    width: w,
    height: 800,
    useContentSize: true,
    enableLargerThanScreen: true,
    paintWhenInitiallyHidden: true,
    webPreferences: { sandbox: true, contextIsolation: true, zoomFactor: SCALE },
  });
  try {
    await shot.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(html));
    shot.webContents.setZoomFactor(SCALE);
    const css = await shot.webContents.executeJavaScript("document.fonts.ready.then(() => Math.ceil(document.documentElement.scrollHeight))");
    const h = Math.min(Math.ceil(css * SCALE), 16000);
    shot.setContentSize(w, h);
    await new Promise((r) => setTimeout(r, 300));
    const img = await shot.webContents.capturePage({ x: 0, y: 0, width: w, height: h });
    try {
      await clipboard.write([new ClipboardItem({ "image/png": new Blob([img.toPNG()], { type: "image/png" }) })]);
    } catch (e) {
      console.warn("[neuronlab] could not copy screenshot to clipboard:", e);
    }
    // Dev aid: NEURONLAB_SHOT_TO=path.png saves there without asking (for automated checks).
    if (process.env.NEURONLAB_SHOT_TO) {
      require("node:fs").writeFileSync(process.env.NEURONLAB_SHOT_TO, img.toPNG());
      return process.env.NEURONLAB_SHOT_TO;
    }
    const { canceled, filePath } = await dialog.showSaveDialog(parent, {
      title: "Save screenshot",
      defaultPath: path.join(app.getPath("downloads"), filename || "neuronlab.png"),
      filters: [{ name: "PNG image", extensions: ["png"] }],
    });
    if (canceled || !filePath) return null;
    require("node:fs").writeFileSync(filePath, img.toPNG());
    return filePath;
  } finally {
    shot.destroy();
  }
});

app.whenReady().then(async () => {
  // Unpackaged runs show the stock Electron icon in the Dock unless we set ours.
  if (process.platform === "darwin" && app.dock) app.dock.setIcon(ICON);
  ensureServer();
  await createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("window-all-closed", () => app.quit());
app.on("quit", () => {
  if (server) server.kill();
});
