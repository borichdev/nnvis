#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use nnvis_core::datasets::{generate_dataset, split_dataset, DatasetBundle, DATASET_PATTERNS};
use nnvis_core::engine::{
    forward_into_scratch, softmax_inplace, trace_single_step, train_one_epoch, OptimizerKind,
    TrainConfig,
};
use nnvis_core::inference::{infer_point, render_grid_rgba};
use nnvis_core::nn::{Activation, CustomMlp, LayerSpec, Scratchpad, StepTrace};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Debug, Clone, Serialize)]
struct ModelSnapshot {
    input_dim: usize,
    output_dim: usize,
    hidden_specs: Vec<LayerSpec>,
    params_count: usize,
    weights: Vec<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Serialize)]
struct VisualPayload {
    weights: Vec<Vec<Vec<f32>>>,
    grid_res: usize,
}

#[derive(Debug, Clone, Serialize)]
struct InferTrace {
    sample_x: [f32; 2],
    target_class: usize,
    activations: Vec<Vec<f32>>,
    probs: Vec<f32>,
}

struct InnerState {
    mlp: CustomMlp,
    pad: Scratchpad,
    dataset: DatasetBundle,
    epoch_offset: usize,
    latest_rgba: Vec<u8>,
    latest_grid_res: usize,
    trace_idx: usize,
}

struct AppState {
    inner: Arc<Mutex<InnerState>>,
    train_running: Arc<AtomicBool>,
    train_paused: Arc<AtomicBool>,
    train_stop: Arc<AtomicBool>,
    step_once: Arc<AtomicBool>,
}

impl AppState {
    fn new() -> Self {
        let ds = generate_dataset("3-Spiral", 360, 0.08, 42, 0.8);
        let hidden = vec![
            LayerSpec {
                neurons: 12,
                activation: Activation::Tanh,
            },
            LayerSpec {
                neurons: 12,
                activation: Activation::Tanh,
            },
        ];
        let mlp = CustomMlp::new(2, hidden, ds.num_classes, 42);
        let pad = Scratchpad::for_model(&mlp);
        let rgba = render_grid_rgba(&mlp, 72);
        Self {
            inner: Arc::new(Mutex::new(InnerState {
                mlp,
                pad,
                dataset: ds,
                epoch_offset: 0,
                latest_rgba: rgba,
                latest_grid_res: 72,
                trace_idx: 0,
            })),
            train_running: Arc::new(AtomicBool::new(false)),
            train_paused: Arc::new(AtomicBool::new(false)),
            train_stop: Arc::new(AtomicBool::new(false)),
            step_once: Arc::new(AtomicBool::new(false)),
        }
    }
}

fn snapshot_of(mlp: &CustomMlp) -> ModelSnapshot {
    ModelSnapshot {
        input_dim: mlp.input_dim,
        output_dim: mlp.output_dim,
        hidden_specs: mlp.hidden_specs.clone(),
        params_count: mlp.count_parameters(),
        weights: mlp.extract_weights(),
    }
}

#[tauri::command]
fn cpu_info() -> String {
    let threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    format!("CPU ({} threads · Rust/Rayon)", threads)
}

#[tauri::command]
fn get_patterns() -> Vec<String> {
    DATASET_PATTERNS.iter().map(|s| s.to_string()).collect()
}

#[tauri::command]
fn generate_dataset_cmd(
    state: State<AppState>,
    pattern: String,
    samples: usize,
    noise: f32,
    seed: u64,
    train_ratio: f32,
) -> DatasetBundle {
    let ds = generate_dataset(&pattern, samples, noise, seed, train_ratio);
    let mut inner = state.inner.lock().unwrap();
    inner.dataset = ds.clone();
    inner.epoch_offset = 0;
    inner.trace_idx = 0;
    ds
}

#[tauri::command]
fn set_custom_dataset(
    state: State<AppState>,
    name: String,
    pts: Vec<[f32; 2]>,
    labels: Vec<usize>,
    train_ratio: f32,
    seed: u64,
) -> DatasetBundle {
    let ds = split_dataset(pts, labels, train_ratio, seed, name, 0.0);
    let mut inner = state.inner.lock().unwrap();
    inner.dataset = ds.clone();
    inner.epoch_offset = 0;
    inner.trace_idx = 0;
    ds
}

#[tauri::command]
fn build_model(state: State<AppState>, hidden_specs: Vec<LayerSpec>, seed: u64) -> ModelSnapshot {
    let mut inner = state.inner.lock().unwrap();
    let out_dim = inner.dataset.num_classes;
    let mlp = CustomMlp::new(2, hidden_specs, out_dim, seed);
    let pad = Scratchpad::for_model(&mlp);
    let res = inner.latest_grid_res;
    inner.latest_rgba = render_grid_rgba(&mlp, res);
    let snap = snapshot_of(&mlp);
    inner.mlp = mlp;
    inner.pad = pad;
    inner.epoch_offset = 0;
    snap
}

#[tauri::command]
fn get_grid_rgba(state: State<AppState>, grid_res: Option<usize>) -> tauri::ipc::Response {
    let mut inner = state.inner.lock().unwrap();
    if let Some(res) = grid_res {
        if res != inner.latest_grid_res || inner.latest_rgba.is_empty() {
            inner.latest_rgba = render_grid_rgba(&inner.mlp, res);
            inner.latest_grid_res = res;
        }
    }
    tauri::ipc::Response::new(inner.latest_rgba.clone())
}

#[tauri::command]
fn infer_point_cmd(state: State<AppState>, x1: f32, x2: f32) -> Vec<f32> {
    let inner = state.inner.lock().unwrap();
    infer_point(&inner.mlp, x1, x2)
}

#[tauri::command]
fn slow_motion_step(
    state: State<AppState>,
    lr: f32,
    optimizer: OptimizerKind,
) -> Result<StepTrace, String> {
    let mut inner = state.inner.lock().unwrap();
    if inner.dataset.x_train.is_empty() {
        return Err("Empty training dataset".to_string());
    }
    let idx = inner.trace_idx % inner.dataset.x_train.len();
    inner.trace_idx += 1;
    let x = inner.dataset.x_train[idx];
    let y = inner.dataset.y_train[idx];

    let InnerState {
        ref mut mlp,
        ref mut pad,
        ..
    } = *inner;
    let trace = trace_single_step(mlp, x, y, pad, lr, optimizer);
    let res = inner.latest_grid_res;
    inner.latest_rgba = render_grid_rgba(&inner.mlp, res);
    Ok(trace)
}

#[tauri::command]
fn slow_motion_infer(
    state: State<AppState>,
    x1: Option<f32>,
    x2: Option<f32>,
) -> Result<InferTrace, String> {
    let mut inner = state.inner.lock().unwrap();
    let (x, y) = if let (Some(px), Some(py)) = (x1, x2) {
        ([px, py], 0)
    } else {
        let xs = if !inner.dataset.x_test.is_empty() {
            &inner.dataset.x_test
        } else {
            &inner.dataset.x_train
        };
        let ys = if !inner.dataset.y_test.is_empty() {
            &inner.dataset.y_test
        } else {
            &inner.dataset.y_train
        };
        if xs.is_empty() {
            return Err("Empty dataset".to_string());
        }
        let idx = inner.trace_idx % xs.len();
        let pair = (xs[idx], ys[idx]);
        inner.trace_idx += 1;
        pair
    };

    let InnerState {
        ref mlp,
        ref mut pad,
        ..
    } = *inner;
    forward_into_scratch(mlp, &x, pad);
    let mut probs = vec![0.0_f32; mlp.output_dim];
    softmax_inplace(&pad.a[mlp.layers.len()], &mut probs);

    Ok(InferTrace {
        sample_x: x,
        target_class: y,
        activations: pad.a.clone(),
        probs,
    })
}

#[tauri::command]
fn start_training(app: AppHandle, state: State<AppState>, cfg: TrainConfig, start_paused: bool) {
    if state.train_running.load(Ordering::SeqCst) {
        return;
    }
    state.train_running.store(true, Ordering::SeqCst);
    state.train_stop.store(false, Ordering::SeqCst);
    state.train_paused.store(start_paused, Ordering::SeqCst);
    state.step_once.store(false, Ordering::SeqCst);

    let inner_arc = Arc::clone(&state.inner);
    let running = Arc::clone(&state.train_running);
    let paused = Arc::clone(&state.train_paused);
    let stop = Arc::clone(&state.train_stop);
    let step_once = Arc::clone(&state.step_once);

    thread::spawn(move || {
        let start_epoch = { inner_arc.lock().unwrap().epoch_offset };

        for ep in (start_epoch + 1)..=(start_epoch + cfg.epochs) {
            while paused.load(Ordering::SeqCst)
                && !stop.load(Ordering::SeqCst)
                && !step_once.load(Ordering::SeqCst)
            {
                thread::sleep(Duration::from_millis(25));
            }
            if stop.load(Ordering::SeqCst) {
                break;
            }

            let was_step = step_once.swap(false, Ordering::SeqCst);
            let (metrics, visual_opt) = {
                let mut guard = inner_arc.lock().unwrap();
                let InnerState {
                    ref mut mlp,
                    ref mut pad,
                    ref dataset,
                    ref mut epoch_offset,
                    ..
                } = *guard;
                let m = train_one_epoch(
                    mlp,
                    dataset,
                    pad,
                    &cfg,
                    ep,
                    start_epoch + cfg.epochs,
                    ep as u64 + dataset.seed,
                );
                *epoch_offset = ep;

                let should_viz = was_step
                    || ep == start_epoch + 1
                    || ep % cfg.update_every.max(1) == 0
                    || ep == start_epoch + cfg.epochs;

                let vis = if should_viz {
                    let rgba = render_grid_rgba(mlp, cfg.grid_res);
                    let weights = mlp.extract_weights();
                    guard.latest_rgba = rgba;
                    guard.latest_grid_res = cfg.grid_res;
                    Some(VisualPayload {
                        weights,
                        grid_res: cfg.grid_res,
                    })
                } else {
                    None
                };
                (m, vis)
            };

            let _ = app.emit("train-metrics", metrics);
            if let Some(v) = visual_opt {
                let _ = app.emit("train-visual", v);
            }
            if was_step {
                paused.store(true, Ordering::SeqCst);
            }
            thread::sleep(Duration::from_millis(4));
        }

        running.store(false, Ordering::SeqCst);
        let _ = app.emit("train-finished", ());
    });
}

#[tauri::command]
fn toggle_pause(state: State<AppState>) -> bool {
    let cur = state.train_paused.load(Ordering::SeqCst);
    let next = !cur;
    state.train_paused.store(next, Ordering::SeqCst);
    next
}

#[tauri::command]
fn step_epoch(state: State<AppState>) {
    state.train_paused.store(true, Ordering::SeqCst);
    state.step_once.store(true, Ordering::SeqCst);
}

#[tauri::command]
fn stop_training(state: State<AppState>) {
    state.train_stop.store(true, Ordering::SeqCst);
    state.train_paused.store(false, Ordering::SeqCst);
}

#[tauri::command]
fn export_model_json(state: State<AppState>) -> Result<String, String> {
    let inner = state.inner.lock().unwrap();
    serde_json::to_string_pretty(&inner.mlp).map_err(|e| e.to_string())
}

#[tauri::command]
fn import_model_json(state: State<AppState>, json_str: String) -> Result<ModelSnapshot, String> {
    let mlp: CustomMlp = serde_json::from_str(&json_str).map_err(|e| e.to_string())?;
    let mut inner = state.inner.lock().unwrap();
    let pad = Scratchpad::for_model(&mlp);
    let res = inner.latest_grid_res;
    inner.latest_rgba = render_grid_rgba(&mlp, res);
    let snap = snapshot_of(&mlp);
    inner.mlp = mlp;
    inner.pad = pad;
    inner.epoch_offset = 0;
    Ok(snap)
}

fn main() {
    tauri::Builder::default()
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![
            cpu_info,
            get_patterns,
            generate_dataset_cmd,
            set_custom_dataset,
            build_model,
            get_grid_rgba,
            infer_point_cmd,
            slow_motion_step,
            slow_motion_infer,
            start_training,
            toggle_pause,
            step_epoch,
            stop_training,
            export_model_json,
            import_model_json,
        ])
        .setup(|app| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.set_focus();
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running nnvis tauri application");
}
