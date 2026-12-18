# Internal Documentation — `nnvis`

Внутренняя техническая документация кодовой базы `nnvis` (3 266 строк кода: Rust + Tauri v2 + Web-UI).

## 1. Разделы документации

* [nnvis_core.md](./nnvis_core.md) — вычислительное ядро на Rust (`nn.rs`, `engine.rs`, `inference.rs`, `datasets.rs`, `lib.rs`).
* [tauri_backend.md](./tauri_backend.md) — Tauri v2 бэкенд (`src-tauri/src/main.rs`): состояние `AppState`, многопоточность, IPC-команды и события.
* [web_frontend.md](./web_frontend.md) — минималистичный фронтенд (`web/app.js`, `graph.js`, `field.js`, `metrics.js`, `datasets.js`).

---

## 2. Общая архитектура и связка слоёв

Проект разделён на три изолированных уровня:

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         web/ (WebView UI)                            │
│  app.js ──► graph.js (SVG + Slow-Motion) / field.js (2D Canvas)      │
│         ──► metrics.js (Loss/Acc Canvas) / datasets.js (CSV/JSON)    │
└───────────────▲──────────────────────────────────┬───────────────────┘
                │ Tauri Events (JSON)              │ Tauri IPC Commands
                │ train-metrics, train-visual      │ invoke(...) / binary Response
┌───────────────┴──────────────────────────────────▼───────────────────┐
│                    src-tauri/src/main.rs (Tauri v2)                  │
│  AppState { inner: Arc<Mutex<InnerState>>, AtomicBool flags }        │
│  Фоновый std::thread для цикла обучения                              │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ Вызовы функций ядра
┌──────────────────────────────────▼───────────────────────────────────┐
│                       nnvis-core/src/ (Rust)                         │
│  nn.rs (CustomMlp, Scratchpad) · engine.rs (forward/backprop/opt)    │
│  inference.rs (Rayon 2D RGBA)  · datasets.rs (10 генераторов)        │
└──────────────────────────────────────────────────────────────────────┘
```

### Ключевые принципы связки
1. **Нулевые аллокации в горячем цикле:** `Scratchpad` выделяет буферы `a`, `z`, `delta`, `grad_w`, `grad_b`, `m_*`, `v_*`, `probs` один раз при вызове `build_model`.
2. **Бинарный канал для 2D-карты решений:** вместо сериализации тысяч пикселей в JSON/base64, Rust возвращает `tauri::ipc::Response(Vec<u8>)` из `get_grid_rgba`, а JS оборачивает буфер в `Uint8ClampedArray` и напрямую передаёт в `ImageData` на `<canvas>`.
3. **Синхронизация обучения и UI:** фоновый `std::thread` в `start_training` захватывает `Mutex<InnerState>` только на время вычисления одной эпохи + рендера сетки (`update_every`), затем отпускает мьютекс, отправляет `train-metrics` / `train-visual` и делает короткий `sleep(4ms)`, чтобы `toggle_pause`, `stop_training` и `infer_point_cmd` не блокировались.
4. **Профиль сборки (`Cargo.toml`):** `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true` → итоговый релизный бинарник `target/release/nnvis-app` весит **5.0 МБ**.
