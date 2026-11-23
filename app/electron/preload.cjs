const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("neuronlab", {
  api: `http://127.0.0.1:${process.env.NEURONLAB_PORT || 8765}`,
  platform: process.platform,
  // Render a standalone HTML page at full height and save it as a PNG (asks where). Resolves to the path or null.
  savePng: (html, width, filename) => ipcRenderer.invoke("save-png", { html, width, filename }),
});
