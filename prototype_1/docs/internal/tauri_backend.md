# `src-tauri` — Бэкенд на Tauri v2

Файл: `src-tauri/src/main.rs` (409 строк). Связывает `nnvis-core` с WebView (`web/`) через команды `#[tauri::command]` и события `AppHandle::emit`.

---

## 1. Состояние приложения

### `struct InnerState`
Защищено `Arc<Mutex<InnerState>>`:
* `mlp: CustomMlp` — текущая активная модель (по умолчанию `2 → 12(Tanh) → 12(Tanh) → 3`).
* `pad: Scratchpad` — рабочие буферы под текущий `mlp`.
* `dataset: DatasetBundle` — текущий датасет (по умолчанию `3-Spiral`, 360 точек, `noise=0.08`, `seed=42`).
* `epoch_offset: usize` — текущая эпоха (сбрасывается при смене модели или датасета).
* `latest_rgba: Vec<u8>` и `latest_grid_res: usize` — кэш последнего отрендеренного 2D-поля.
* `trace_idx: usize` — курсор для поочерёдного выбора точки в `slow_motion_step` / `slow_motion_infer`.

### `struct AppState`
Хранит `inner: Arc<Mutex<InnerState>>` и атомарные флаги управления потоком обучения:
* `train_running: Arc<AtomicBool>`
* `train_paused: Arc<AtomicBool>`
* `train_stop: Arc<AtomicBool>`
* `step_once: Arc<AtomicBool>`

### Вспомогательные структуры и функции
* `ModelSnapshot` — `{ input_dim, output_dim, hidden_specs, params_count, weights }`.
* `VisualPayload` — `{ weights, grid_res }` (отправляется при визуализации эпохи).
* `InferTrace` — `{ sample_x, target_class, activations, probs }`.
* `snapshot_of(mlp: &CustomMlp) -> ModelSnapshot` — формирует снимок модели для фронтенда.

---

## 2. IPC-команды (`#[tauri::command]`)

| Команда | Аргументы | Возвращает | Назначение |
| :--- | :--- | :--- | :--- |
| `cpu_info` | — | `String` | Число доступных потоков CPU (`thread::available_parallelism`) |
| `get_patterns` | — | `Vec<String>` | Список из 10 встроенных паттернов `DATASET_PATTERNS` |
| `generate_dataset_cmd` | `pattern`, `samples`, `noise`, `seed`, `train_ratio` | `DatasetBundle` | Генерирует синтетический датасет, сбрасывает `epoch_offset` и `trace_idx` |
| `set_custom_dataset` | `name`, `pts`, `labels`, `train_ratio`, `seed` | `DatasetBundle` | Принимает распарсенные в JS точки CSV/JSON, нормализует и делит на train/test |
| `build_model` | `hidden_specs`, `seed` | `ModelSnapshot` | Пересобирает `CustomMlp` и `Scratchpad`, пересчитывает `latest_rgba` |
| `get_grid_rgba` | `grid_res: Option<usize>` | `tauri::ipc::Response` | Отдаёт сырые `RGBA` байты (`Vec<u8>`) без JSON-сериализации; пересчитывает сетку при смене `grid_res` |
| `infer_point_cmd` | `x1`, `x2` | `Vec<f32>` | Быстрый точечный инференс под курсором на 2D-поле |
| `slow_motion_step` | `lr`, `optimizer` | `Result<StepTrace, String>` | 1 шаг `trace_single_step` на очередной точке `x_train[trace_idx]` + обновление `latest_rgba` |
| `slow_motion_infer` | `x1: Option<f32>`, `x2: Option<f32>` | `Result<InferTrace, String>` | Прямой проход без обновления весов: либо по переданной точке прицела `(x1, x2)`, либо по следующей точке датасета |
| `start_training` | `cfg: TrainConfig`, `start_paused: bool` | `()` | Запускает фоновый `std::thread` цикла эпох |
| `toggle_pause` | — | `bool` | Инвертирует `train_paused` и возвращает новое состояние |
| `step_epoch` | — | `()` | Ставит паузу и взводит `step_once` на 1 эпоху |
| `stop_training` | — | `()` | Взводит `train_stop` для выхода из потока обучения |
| `export_model_json` | — | `Result<String, String>` | Сериализует `CustomMlp` в JSON |
| `import_model_json` | `json_str: String` | `Result<ModelSnapshot, String>` | Восстанавливает `CustomMlp` из JSON, пересоздаёт `Scratchpad` и `latest_rgba` |

---

## 3. События от Rust к Web-UI (`AppHandle::emit`)

1. **`train-metrics`** (`StepMetrics`) — отправляется после каждой эпохи (обновляет KPI-строку и графики `Loss`/`Accuracy`).
2. **`train-visual`** (`VisualPayload`) — отправляется на первой эпохе, каждые `cfg.update_every` эпох и на финальной эпохе. Фронтенд обновляет веса графа, запрашивает `get_grid_rgba` и при наличии прицела `pinnedXY` вызывает `slow_motion_infer`.
3. **`train-finished`** (`()`) — отправляется при завершении или остановке цикла обучения для разблокировки UI.
