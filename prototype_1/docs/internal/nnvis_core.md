# `nnvis-core` — Вычислительное ядро на Rust

Крейт `nnvis-core` (`nnvis-core/Cargo.toml`) не зависит от Tauri и UI. Зависимости: `rand = "0.8"`, `rayon = "1.10"`, `serde = "1"`.

---

## 1. Модуль `nnvis-core/src/nn.rs`

Описывает структуры данных многослойного перцептрона, функции активации, буферы памяти и снимок шага.

### `enum Activation`
Варианты: `ReLU`, `Tanh`, `Sigmoid`, `LeakyReLU`, `GELU`, `Linear`.
* `apply(self, x: f32) -> f32` — прямое вычисление активации. Для `GELU` используется быстрая `tanh`-аппроксимация `0.5 * x * (1 + tanh(0.79788456 * (x + 0.044715 * x³)))`.
* `deriv_from_z(self, z: f32, a: f32) -> f32` — производная активации по преактивации `z` (или по готовому выходу `a`, например `1 - a²` для `Tanh`, `a * (1 - a)` для `Sigmoid`), используемая при обратном проходе.

### `struct LayerSpec` и `struct LinearLayer`
* `LayerSpec { neurons: usize, activation: Activation }` — спецификация скрытого слоя, приходящая из конструктора UI.
* `LinearLayer` хранит:
  * `in_dim`, `out_dim`, `activation`;
  * `weights: Vec<f32>` — плоская матрица весов размерности `out_dim * in_dim` в порядке row-major (`weights[o * in_dim + i]`);
  * `biases: Vec<f32>` — вектор смещений длиной `out_dim`.
* `LinearLayer::new(in_dim, out_dim, activation, rng)` — инициализация весов по He (`sqrt(2 / in_dim)`) для `ReLU`/`LeakyReLU`/`GELU` и по Xavier (`sqrt(1 / in_dim)`) для остальных, смещения нулями.

### `struct CustomMlp`
* Поля: `input_dim`, `output_dim`, `hidden_specs: Vec<LayerSpec>`, `layers: Vec<LinearLayer>`.
* `CustomMlp::new(input_dim, hidden_specs, output_dim, seed)` — собирает скрытые слои по `hidden_specs` и добавляет выходной слой с `Activation::Linear` (логиты для последующего `Softmax`).
* `count_parameters(&self) -> usize` — суммарное число обучаемых параметров (`weights.len() + biases.len()` по всем слоям).
* `extract_weights(&self) -> Vec<Vec<Vec<f32>>>` — преобразует плоские `weights` в `[layer][out][in]` для передачи в SVG-граф фронтенда.

### `struct Scratchpad`
Предварительно выделенная рабочая память модели:
* `a: Vec<Vec<f32>>` — выходы всех слоёв, где `a[0]` — входной вектор `[x1, x2]`, а `a[layers.len()]` — выходные логиты.
* `z: Vec<Vec<f32>>` — преактивации каждого слоя (`W·x + b`).
* `delta: Vec<Vec<f32>>` — локальные градиенты ошибки `∂L/∂z` каждого слоя.
* `grad_w`, `grad_b` — накопленные градиенты по мини-батчу.
* `m_w`, `v_w`, `m_b`, `v_b` — буферы моментов 1-го и 2-го порядков для `Adam`, `SGD` (`m_*` как velocity) и `RMSprop` (`v_*`), `step_t: u64` — счётчик шагов оптимизатора.
* `probs: Vec<f32>` — буфер вероятностей Softmax.
* `Scratchpad::for_model(mlp)` — однократное выделение всех векторов.
* `Scratchpad::zero_grads(&mut self)` — обнуление `grad_w` и `grad_b` перед батчем через `.fill(0.0)`.

### `struct StepTrace`
Снимок одного шага обучения (`Slow Train`): `sample_x`, `target_class`, `loss`, `lr`, `activations`, `deltas`, `grad_w`, `w_before`, `w_after`.

---

## 2. Модуль `nnvis-core/src/engine.rs`

Реализует математику обучения, оптимизаторы, оценку точности и пошаговую трассировку.

* `enum OptimizerKind` (`Adam`, `SGD`, `RMSprop`), `struct TrainConfig`, `struct StepMetrics`.
* `softmax_inplace(logits: &[f32], probs: &mut [f32])` — численно стабильный Softmax (с вычитанием `max(logits)`).
* `forward_into_scratch(mlp, x, pad)` — прямой проход без аллокаций: записывает вход в `pad.a[0]`, затем для каждого слоя считает `z` и `a` через `split_at_mut`.
* `backward_accumulate(mlp, target, pad) -> f32` — вычисляет Cross-Entropy Loss (`-ln(probs[target])`), стартовую дельту выходного слоя `probs - one_hot(target)`, распространяет `delta` от последнего слоя к первому, накапливает `grad_w` и `grad_b` в `pad`.
* `apply_optimizer(mlp, pad, batch_len, lr, opt)` — усредняет градиенты на `1 / batch_len`, инкрементирует `pad.step_t` и обновляет `weights`/`biases`:
  * `Adam`: `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8` с bias-correction.
  * `SGD`: с моментом `0.9`.
  * `RMSprop`: `α = 0.99`, `ε = 1e-8`.
* `evaluate_split(mlp, xs, ys, pad) -> (f32, f32)` — прогон выборки и расчёт `(mean_loss, accuracy)` без аллокаций.
* `train_one_epoch(mlp, ds, pad, cfg, epoch, total_epochs, rng_seed) -> StepMetrics` — перемешивает индексы `0..n_train`, делит на батчи `batch_size`, обновляет веса, замеряет `step_ms` и `samples_per_sec`, оценивает `train`/`test` метрики.
* `trace_single_step(mlp, sample_x, target_class, pad, lr, opt) -> StepTrace` — сохраняет `w_before`, делает 1 `forward + backward + apply_optimizer` на одной точке и возвращает `StepTrace` с `w_after` для анимации в `MLPGraph`.

---

## 3. Модуль `nnvis-core/src/inference.rs`

Отвечает за инференс в точке и параллельный рендер 2D-поля решений.

* `CLASS_RGB: [[f32; 3]; 3]` — палитра классов: Cyan `[0, 229, 255]`, Coral Red `[255, 77, 109]`, Mint Green `[0, 255, 136]`.
* `infer_point(mlp, x1, x2) -> Vec<f32>` — быстрый прямой проход с двумя переиспользуемыми буферами `buf_a`/`buf_b` и `softmax_inplace`.
* `render_grid_rgba(mlp, grid_res) -> Vec<u8>` — генерирует карту вероятностей `grid_res × grid_res` в координатах `[-1.05, 1.05]²`. Через `rayon::par_chunks_mut(res * 4)` каждая строка пикселей считается параллельно на всех потоках CPU, смешивает цвета классов по вероятностям с яркостью `intensity` (зависит от уверенности `conf`) и пишет 4 байта `RGBA`.

---

## 4. Модуль `nnvis-core/src/datasets.rs`

* `DATASET_PATTERNS` — 10 паттернов: `Spiral`, `3-Spiral`, `Circles`, `Concentric Rings (3)`, `Moons`, `XOR`, `Checkerboard`, `Sine Wave`, `Ring & Cross`, `Blobs`.
* `randn(rng)` — нормальное распределение (преобразование Бокса — Мюллера).
* `normalize_xy(pts)` — центрирование и масштабирование координат в `[-0.92, 0.92]`.
* `split_dataset(pts, labels, train_ratio, seed, name, noise) -> DatasetBundle` — нормализует, перемешивает по `StdRng(seed)` и делит на `x_train`/`y_train` и `x_test`/`y_test`.
* `generate_dataset(pattern, samples, noise, seed, train_ratio) -> DatasetBundle` — генерация выбранного паттерна.

---

## 5. Тесты (`nnvis-core/src/lib.rs`)

* `test_xor_convergence_and_inference` — обучает `2 → 12(Tanh) → 12(Tanh) → 2` на `XOR` (120 эпох, проверяет `train_acc > 0.85`), проверяет длину буфера `render_grid_rgba(&mlp, 32)` (`4096` байт) и сумму вероятностей `infer_point`.
* `test_slow_motion_step_trace` — проверяет `trace_single_step` на корректность размерностей `activations`, `deltas` и конечность `loss`.
