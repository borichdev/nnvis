import {
  DATASET_PATTERNS,
  inspectCsvText,
  loadCsvFromText,
  loadJsonFromText,
} from "./datasets.js";
import { DecisionField } from "./field.js";
import { MLPGraph } from "./graph.js";
import { MetricsCharts } from "./metrics.js";

const VAULT_KEY = "nnvis_saved_models_v2";
const $ = (id) => document.getElementById(id);
const tauriCore = window.__TAURI__?.core;
const tauriEvent = window.__TAURI__?.event;

async function invoke(cmd, args = {}) {
  if (!tauriCore?.invoke) throw new Error("Tauri IPC недоступен.");
  return tauriCore.invoke(cmd, args);
}

let isTraining = false;
let isPaused = false;

const patternSel = $("ds-pattern");
DATASET_PATTERNS.forEach((p) => {
  const opt = document.createElement("option");
  opt.value = opt.textContent = p;
  patternSel.appendChild(opt);
});
patternSel.value = "3-Spiral";

const charts = new MetricsCharts($("chart-loss"), $("chart-acc"));
const field = new DecisionField(
  $("field-canvas"),
  async (x, y) => {
    try { return await invoke("infer_point_cmd", { x1: x, x2: y }); } catch { return null; }
  },
  async (px, py) => {
    if (px === null || py === null) {
      graph.lastInferTrace = null;
      graph._renderNodeLabels();
      graph._applyStyles();
      return;
    }
    graph.showSlowInfer(await invoke("slow_motion_infer", { x1: px, x2: py }));
  }
);

const graph = new MLPGraph(
  $("mlp-svg"),
  $("graph-inspector"),
  $("graph-params"),
  async (layers) => {
    if (!isTraining) await rebuildBackendModel(layers);
  }
);

const mapDs = (ds) => ({
  name: ds.name,
  XTrain: ds.x_train,
  yTrain: ds.y_train,
  XTest: ds.x_test,
  yTest: ds.y_test,
  numClasses: ds.num_classes,
  seed: ds.seed,
  noise: ds.noise,
});

async function refreshFieldHeatmap(res) {
  const buf = await invoke("get_grid_rgba", { gridRes: res });
  field.setHeatmap(new Uint8ClampedArray(buf), res);
}

async function rebuildBackendModel(layers = graph.layers) {
  const seed = parseInt($("ds-seed").value, 10) || 42;
  const snap = await invoke("build_model", { hiddenSpecs: layers, seed });
  graph.clearTraces();
  graph.setIODims(snap.input_dim, snap.output_dim);
  graph.updateWeights(snap.weights);
  $("graph-params").textContent = `Params: ${snap.params_count}`;
  charts.reset();
  ["m-epoch", "m-trl", "m-tel", "m-tra", "m-tea", "m-spd"].forEach((id) => ($(id).textContent = "—"));
  await refreshFieldHeatmap(parseInt($("hp-grid").value, 10) || 72);
}

function updateButtons() {
  const btnTrain = $("btn-train");
  btnTrain.textContent = isTraining ? (isPaused ? "▶ Resume" : "❚❚ Pause") : "▶ Train";
  const busy = isTraining && !isPaused;
  $("btn-slow-train").disabled = busy;
  $("btn-slow-infer").disabled = busy;
  graph.setLocked(isTraining);
  [
    "btn-gen", "btn-load-ds", "hp-epochs", "hp-batch", "hp-lr", "hp-opt",
    "btn-mv-save", "btn-mv-load", "btn-mv-del", "btn-mv-export", "btn-mv-import",
  ].forEach((id) => ($(id).disabled = isTraining));
}

function readTrainConfig() {
  return {
    epochs: parseInt($("hp-epochs").value, 10) || 250,
    batch_size: parseInt($("hp-batch").value, 10) || 32,
    lr: parseFloat($("hp-lr").value) || 0.02,
    optimizer: $("hp-opt").value || "Adam",
    update_every: parseInt($("hp-viz").value, 10) || 2,
    grid_res: parseInt($("hp-grid").value, 10) || 72,
  };
}

async function generateCurrentDataset() {
  const pattern = $("ds-pattern").value;
  const samples = parseInt($("ds-samples").value, 10) || 360;
  const noise = parseFloat($("ds-noise").value) || 0.1;
  const seed = parseInt($("ds-seed").value, 10) || 42;
  const split = (parseFloat($("ds-split").value) || 80) / 100.0;
  const ds = mapDs(await invoke("generate_dataset_cmd", { pattern, samples, noise, seed, trainRatio: split }));
  field.setDataset(ds);
  $("ds-info").textContent = `${ds.name} · ${ds.XTrain.length + ds.XTest.length} pts · ${ds.numClasses} cls`;
  await rebuildBackendModel();
}

async function bindTauriEvents() {
  if (!tauriEvent?.listen) return;
  await tauriEvent.listen("train-metrics", ({ payload: m }) => {
    $("m-epoch").textContent = `${m.epoch}/${m.total_epochs}`;
    $("m-trl").textContent = m.train_loss.toFixed(4);
    $("m-tel").textContent = m.test_loss.toFixed(4);
    $("m-tra").textContent = `${(m.train_acc * 100).toFixed(1)}%`;
    $("m-tea").textContent = `${(m.test_acc * 100).toFixed(1)}%`;
    $("m-spd").textContent = `${m.step_ms.toFixed(2)}ms · ${Math.round(m.samples_per_sec)}/s`;
    charts.push(m.train_loss, m.test_loss, m.train_acc, m.test_acc);
  });
  await tauriEvent.listen("train-visual", async ({ payload: v }) => {
    graph.updateWeights(v.weights);
    await refreshFieldHeatmap(v.grid_res);
    if (field.pinnedXY) {
      const [px, py] = field.pinnedXY;
      graph.showSlowInfer(await invoke("slow_motion_infer", { x1: px, x2: py }));
    }
  });
  await tauriEvent.listen("train-finished", () => {
    isTraining = false;
    isPaused = false;
    updateButtons();
  });
}

$("btn-gen").addEventListener("click", generateCurrentDataset);
$("btn-rnd-seed").addEventListener("click", () => {
  $("ds-seed").value = Math.floor(Math.random() * 999999);
  generateCurrentDataset();
});

$("btn-train").addEventListener("click", async () => {
  if (!isTraining) {
    isTraining = true;
    isPaused = false;
    graph.clearTraces();
    updateButtons();
    await invoke("start_training", { cfg: readTrainConfig(), startPaused: false });
  } else {
    isPaused = await invoke("toggle_pause");
    if (!isPaused) graph.clearTraces();
    updateButtons();
  }
});

$("btn-slow-train").addEventListener("click", async () => {
  if (isTraining && !isPaused) return;
  const cfg = readTrainConfig();
  graph.animateSlowTrain(await invoke("slow_motion_step", { lr: cfg.lr, optimizer: cfg.optimizer }));
  await refreshFieldHeatmap(cfg.grid_res);
});

$("btn-slow-infer").addEventListener("click", async () => {
  if (isTraining && !isPaused) return;
  const args = field.pinnedXY ? { x1: field.pinnedXY[0], x2: field.pinnedXY[1] } : {};
  graph.showSlowInfer(await invoke("slow_motion_infer", args));
});

$("btn-reset").addEventListener("click", async () => {
  if (isTraining) await invoke("stop_training");
  isTraining = false;
  isPaused = false;
  field.pinnedXY = null;
  field.draw();
  graph.clearTraces();
  updateButtons();
  await rebuildBackendModel();
});

$("btn-add-layer").addEventListener("click", () => graph.addLayer());
$("btn-del-layer").addEventListener("click", () => graph.removeLayer());
$("btn-fit-graph").addEventListener("click", () => graph.fit());

$("btn-load-ds").addEventListener("click", () => $("file-ds-input").click());
$("file-ds-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  e.target.value = "";
  const split = (parseFloat($("ds-split").value) || 80) / 100.0;
  const seed = parseInt($("ds-seed").value, 10) || 42;

  let parsed = null;
  if (file.name.toLowerCase().endsWith(".json")) {
    parsed = loadJsonFromText(text);
  } else {
    const schema = inspectCsvText(text);
    if (schema.headers.length <= 3) {
      parsed = loadCsvFromText(text);
    } else {
      $("csv-meta").textContent = `Файл: ${file.name} (${schema.rowCount} строк). Выберите признаки:`;
      ["csv-x1", "csv-x2", "csv-lbl"].forEach((id, idx) => {
        const sel = $(id);
        sel.innerHTML = "";
        schema.headers.forEach((h, colIdx) => {
          const opt = document.createElement("option");
          opt.value = String(colIdx);
          opt.textContent = `${colIdx}: ${h}`;
          sel.appendChild(opt);
        });
        sel.value = String(idx < 2 ? schema.numericCols[idx] ?? idx : schema.headers.length - 1);
      });
      $("csv-modal").classList.remove("hidden");
      parsed = await new Promise((resolve) => {
        $("csv-ok").onclick = () => {
          $("csv-modal").classList.add("hidden");
          resolve(loadCsvFromText(text, parseInt($("csv-x1").value, 10), parseInt($("csv-x2").value, 10), parseInt($("csv-lbl").value, 10)));
        };
        $("csv-cancel").onclick = () => { $("csv-modal").classList.add("hidden"); resolve(null); };
      });
    }
  }
  if (!parsed) return;
  const ds = mapDs(await invoke("set_custom_dataset", { name: file.name, pts: parsed.pts, labels: parsed.labels, trainRatio: split, seed }));
  field.setDataset(ds);
  $("ds-info").textContent = `${ds.name} · ${ds.XTrain.length + ds.XTest.length} pts · ${ds.numClasses} cls`;
  await rebuildBackendModel();
});

const readVault = () => { try { return JSON.parse(localStorage.getItem(VAULT_KEY) || "{}"); } catch { return {}; } };
function refreshVaultSelect(selectName = null) {
  const vault = readVault();
  const sel = $("mv-list");
  sel.innerHTML = "";
  Object.keys(vault).forEach((name) => {
    const opt = document.createElement("option");
    opt.value = opt.textContent = name;
    sel.appendChild(opt);
  });
  if (selectName && vault[selectName]) sel.value = selectName;
}

$("btn-mv-save").addEventListener("click", async () => {
  const name = prompt("Имя модели:", `${$("ds-pattern").value.toLowerCase().replace(/\s+/g, "_")}_mlp`);
  if (!name?.trim()) return;
  const vault = readVault();
  vault[name.trim()] = await invoke("export_model_json");
  localStorage.setItem(VAULT_KEY, JSON.stringify(vault));
  refreshVaultSelect(name.trim());
});

$("btn-mv-load").addEventListener("click", async () => {
  const name = $("mv-list").value;
  const vault = readVault();
  if (!name || !vault[name]) return;
  const snap = await invoke("import_model_json", { jsonStr: vault[name] });
  graph.setArchitecture(snap.hidden_specs, snap.input_dim, snap.output_dim);
  graph.updateWeights(snap.weights);
  await refreshFieldHeatmap(parseInt($("hp-grid").value, 10) || 72);
});

$("btn-mv-del").addEventListener("click", () => {
  const name = $("mv-list").value;
  if (!name) return;
  const vault = readVault();
  delete vault[name];
  localStorage.setItem(VAULT_KEY, JSON.stringify(vault));
  refreshVaultSelect();
});

$("btn-mv-export").addEventListener("click", async () => {
  const blob = new Blob([await invoke("export_model_json")], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "model.nnvis.json";
  a.click();
});

$("btn-mv-import").addEventListener("click", () => $("file-model-input").click());
$("file-model-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const snap = await invoke("import_model_json", { jsonStr: await file.text() });
  e.target.value = "";
  graph.setArchitecture(snap.hidden_specs, snap.input_dim, snap.output_dim);
  graph.updateWeights(snap.weights);
  await refreshFieldHeatmap(parseInt($("hp-grid").value, 10) || 72);
});

function initTooltips() {
  const tip = document.createElement("div");
  tip.className = "floating-tip";
  document.body.appendChild(tip);
  document.querySelectorAll(".help-icon[data-tip]").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      tip.textContent = el.getAttribute("data-tip") || "";
      const r = el.getBoundingClientRect();
      tip.classList.add("visible");
      tip.style.left = `${Math.min(window.innerWidth - (tip.offsetWidth || 240) - 10, r.right + 12)}px`;
      tip.style.top = `${Math.max(8, Math.min(window.innerHeight - (tip.offsetHeight || 60) - 8, r.top - 4))}px`;
    });
    el.addEventListener("mouseleave", () => tip.classList.remove("visible"));
  });
}

async function bootstrap() {
  initTooltips();
  refreshVaultSelect();
  await bindTauriEvents();
  $("cpu-info").textContent = `● ${await invoke("cpu_info")}`;
  await generateCurrentDataset();
  updateButtons();
}

bootstrap().catch((err) => console.error(err));
