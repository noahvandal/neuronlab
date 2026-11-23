// Renders build/icon.svg to build/icon.png (1024) and build/icon.icns. Run: npx electron build/render-icon.cjs
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");

app.whenReady().then(async () => {
  const svg = fs.readFileSync(path.join(__dirname, "icon.svg"), "utf8");
  const win = new BrowserWindow({ width: 1024, height: 1024, show: false, frame: false, transparent: true, useContentSize: true });
  const html = `<html><body style="margin:0;background:transparent">${svg}</body></html>`;
  await win.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(html));
  const img = (await win.webContents.capturePage()).resize({ width: 1024, height: 1024, quality: "best" });
  fs.writeFileSync(path.join(__dirname, "icon.png"), img.toPNG());
  const set = path.join(__dirname, "icon.iconset");
  fs.mkdirSync(set, { recursive: true });
  for (const s of [16, 32, 128, 256, 512]) {
    fs.writeFileSync(path.join(set, `icon_${s}x${s}.png`), img.resize({ width: s, height: s, quality: "best" }).toPNG());
    fs.writeFileSync(path.join(set, `icon_${s}x${s}@2x.png`), img.resize({ width: s * 2, height: s * 2, quality: "best" }).toPNG());
  }
  execFileSync("iconutil", ["-c", "icns", set, "-o", path.join(__dirname, "icon.icns")]);
  fs.rmSync(set, { recursive: true });
  app.quit();
});
