# `web/` — Фронтенд и визуализация (1 828 строк)

Минималистичный интерфейс без внешних JS-фреймворков (чистый ES-модульный JavaScript, SVG и Canvas 2D). Конфигурация Tauri (`src-tauri/tauri.conf.json`) задаёт `"withGlobalTauri": true`, благодаря чему фронтенд общается с Rust через `window.__TAURI__.core.invoke` и `window.__TAURI__.event.listen`.

---

## 1. `web/app.js` (327 строк) — контроллер приложения

Связывает DOM-элементы, графики, граф и Tauri IPC.

* `invoke(cmd, args)` — обёртка над `window.__TAURI__.core.invoke`.
* `mapDs(ds)` — маппинг `snake_case` полей Rust `DatasetBundle` (`x_train`, `y_train`, `x_test`, `y_test`, `num_classes`) в `camelCase` для `DecisionField`.
* `refreshFieldHeatmap(res)` — вызывает `get_grid_rgba` и передаёт бинарный `Uint8ClampedArray` в `field.setHeatmap(...)`.
* `rebuildBackendModel(layers)` — пересобирает модель в Rust (`build_model`), очищает следы `Slow Train`/`Slow Infer` (`graph.clearTraces()`), обновляет счётчик параметров, сбрасывает графики и KPI-строку, перерисовывает 2D-поле.
* `updateButtons()` — синхронизирует текст/блокировку кнопок (`▶ Train` / `❚❚ Pause` / `▶ Resume`, `Slow Train`, `Slow Infer`) и блокировку редактирования графа во время обучения.
* `readTrainConfig()` — читает значения из `#hp-epochs`, `#hp-batch`, `#hp-lr`, `#hp-opt`, `#hp-viz`, `#hp-grid`.
* `generateCurrentDataset()` — вызывает `generate_dataset_cmd`, передаёт датасет в `DecisionField` и пересобирает модель.
* `bindTauriEvents()` — подписка на `train-metrics`, `train-visual` (также обновляет `Slow Infer` для закреплённой точки `field.pinnedXY`) и `train-finished`.
* `readVault()` / `refreshVaultSelect()` — хранение экспортированных JSON-моделей в `localStorage` (`nnvis_saved_models_v2`).
* `initTooltips()` — плавающий тултип `.floating-tip` для `.help-icon[data-tip]`, позиционируемый справа от иконки с защитой от выхода за край окна.
* `bootstrap()` — точка входа: инициализирует тултипы, Vault, события Tauri, запрашивает `cpu_info`, генерирует стартовый датасет `3-Spiral`.

---

## 2. `web/graph.js` (544 строки) — `class MLPGraph`

Интерактивный SVG-конструктор архитектуры и визуализатор градиентов.

* **Слои SVG:** `gEdges` (связи), `gAnim` (импульсы градиентов), `gNodes` (нейроны), `gLabels` (подложки `nodeBgEls` + текст `nodeLabelEls` слева от каждого нейрона), `gControls` (кнопки `+`/`-` нейронов и переключение активации).
* `setIODims(inDim, outDim)` / `setArchitecture(layers, inDim, outDim)` — обновление структуры при смене датасета или импорте модели.
* `addLayer()` / `removeLayer()` — добавление (до 6 скрытых слоёв) и удаление скрытого слоя с вызовом `onChange`.
* `_changeNeurons(hIdx, delta)` / `_cycleAct(hIdx)` — изменение числа нейронов (`1..20`) и циклическое переключение активации (`ReLU → Tanh → Sigmoid → LeakyReLU → GELU → Linear`).
* `updateWeights(weights)` — сохраняет матрицы весов и вызывает `_applyStyles()`.
* `clearTraces()` — отменяет текущую `requestAnimationFrame`-анимацию, очищает `gAnim`, сбрасывает `lastTrace` и `lastInferTrace`, скрывает плашки у нейронов.
* `showSlowInfer(trace)` — отображает активации `a` (вход/скрытые слои) и вероятности `%` (выходной слой) слева от каждого нейрона.
* `animateSlowTrain(trace)` — запускает послойную анимацию обратного распространения ошибки от выхода ко входу (`stroke-dasharray` / `stroke-dashoffset` через `requestAnimationFrame`): зелёный импульс при росте веса (`dw >= 0`), красный при уменьшении (`dw < 0`), связи с околонулевым градиентом отфильтровываются.
* `_setBadgeText(key, spans)` / `_renderNodeLabels()` — отрисовка контрастных тёмных плашек слева от нейронов:
  * для `Slow Train`: `w̄` (средний входящий вес), знак сдвига `(+)`/`(−)` и локальный градиент `δ`;
  * для `Slow Infer`: `a=...` и `%` на выходе.
* `_applyStyles()` — окраска рёбер по знаку и модулю веса, подсветка связей выбранного нейрона и обновление строки `#graph-inspector`.
* `fit()` / `_applyViewBox()` — сброс и пересчёт `viewBox` при зуме колесом мыши и панорамировании.

---

## 3. `web/field.js` (217 строк) — `class DecisionField`

Canvas-визуализация 2D-пространства `[-1.05, 1.05]²`.

* `_bindEvents()` — отслеживает:
  * `mousemove` / `mouseleave` — пересчёт экранных координат в `(x, y)` и вызов `onProbe(x, y)` для вывода вероятностей под курсором;
  * `click` — установка прицела `pinnedXY = [x, y]` и вызов `onPinPoint(x, y)` (запускает `slow_motion_infer`);
  * `contextmenu` (ПКМ) — снятие прицела (`pinnedXY = null`);
  * `ResizeObserver` — адаптивное изменение размеров canvas.
* `setDataset(ds)` / `setHeatmap(rgba, res)` / `clearHeatmap()` — обновление точек выборки и RGBA-карты решений.
* `draw()` — рисует heatmap, оси координат, точки `XTrain` (круги), `XTest` (квадраты), белый прицел `pinnedXY`, перекрестие курсора и бейдж с вероятностями классов.

---

## 4. `web/metrics.js` (102 строки) — `class MetricsCharts`

Два 2D-графика (`chart-loss` и `chart-acc`) на `<canvas>`:
* `reset()` / `push(trL, teL, trA, teA)` / `draw()`.
* `_drawOne(...)` — автоматическое масштабирование оси Y для Loss и фиксированный диапазон `[0, 1]` для Accuracy, пунктирная сетка и две серии кривых (`Train` и `Test`).

---

## 5. `web/datasets.js` (102 строки) — парсер CSV/JSON

* `DATASET_PATTERNS` — список названий 10 встроенных паттернов.
* `detectDelimiter(text)` — автоопределение разделителя (`,`, `;`, `\t`).
* `inspectCsvText(text)` — определение наличия заголовка, числовых колонок и числа строк.
* `loadCsvFromText(...)` / `loadJsonFromText(...)` / `finalizeCustom(...)` — парсинг пользовательских таблиц (до 3 классов) и передача массивов `pts` и `labels` в Rust-команду `set_custom_dataset`.
