const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("neuronlab", {
  // NEURONLAB_API points the app at a remote server (e.g. the URL `modal serve cloud/modal_app.py` prints).
  api: (process.env.NEURONLAB_API || `http://127.0.0.1:${process.env.NEURONLAB_PORT || 8765}`).replace(/\/$/, ""),
  platform: process.platform,
  // Render a standalone HTML page at full height and save it as a PNG (asks where). Resolves to the path or null.
  savePng: (html, width, filename) => ipcRenderer.invoke("save-png", { html, width, filename }),
});
