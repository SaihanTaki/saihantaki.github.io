// Renders raw Excalidraw scenes (see layouts/partials/excalidraw.html) as SVG.
// Loaded as a module, so it runs once per page however many drawings there are.
const base = "https://cdn.jsdelivr.net/npm/@excalidraw/excalidraw@0.18.1";
window.EXCALIDRAW_ASSET_PATH = base + "/dist/prod/";
let exportToSvg;
try {
  ({ exportToSvg } = await import(base + "/+esm"));
} catch (err) {
  document.querySelectorAll(".excalidraw__status").forEach((el) => {
    el.textContent = "Could not load the Excalidraw renderer (" + err.message + ").";
  });
  throw err;
}

const isDark = () => document.documentElement.classList.contains("dark");
const figures = [...document.querySelectorAll("[data-excalidraw-src]")];

const scenes = await Promise.all(figures.map(async (fig) => {
  try {
    const res = await fetch(fig.dataset.excalidrawSrc);
    if (!res.ok) throw new Error(res.status + " " + res.statusText);
    return await res.json();
  } catch (err) {
    fig.querySelector(".excalidraw__status").textContent = "Could not load drawing (" + err.message + ").";
    return null;
  }
}));

const render = async () => {
  const dark = isDark();
  await Promise.all(figures.map(async (fig, i) => {
    const scene = scenes[i];
    if (!scene) return;
    const svg = await exportToSvg({
      elements: (scene.elements || []).filter((el) => !el.isDeleted),
      files: scene.files || {},
      appState: {
        ...(scene.appState || {}),
        exportBackground: false,
        exportWithDarkMode: dark,
        exportPadding: 16,
      },
    });
    svg.removeAttribute("width");
    svg.removeAttribute("height");
    // Natural size, shrunk to fit narrow screens.
    const [, , w] = (svg.getAttribute("viewBox") || "").split(" ").map(Number);
    if (w) svg.style.width = w + "px";
    svg.style.maxWidth = "100%";
    svg.style.height = "auto";
    fig.querySelector(".excalidraw__canvas").replaceChildren(svg);
  }));
};

await render();
let last = isDark();
new MutationObserver(() => {
  if (isDark() !== last) { last = isDark(); render(); }
}).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  
