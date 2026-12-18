// Отзывчивый, растяжимый SVG-граф конструктора MLP

const ACTIVATION_NAMES = ["ReLU", "Tanh", "Sigmoid", "LeakyReLU", "GELU", "Linear"];

const SVG_NS = "http://www.w3.org/2000/svg";

export class MLPGraph {
  constructor(svgEl, inspectorEl, paramsEl, onChange) {
    this.svg = svgEl;
    this.inspectorEl = inspectorEl;
    this.paramsEl = paramsEl;
    this.onChange = onChange;

    this.layers = [
      { neurons: 6, activation: "Tanh" },
      { neurons: 6, activation: "Tanh" },
    ];
    this.inputDim = 2;
    this.outputDim = 2;
    this.weights = null;
    this.selected = null; // { col, idx }
    this.locked = false;

    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this.isPanning = false;
    this.lastPt = null;

    this.edgeEls = new Map();
    this.nodeEls = new Map();
    this.nodeLabelEls = new Map();
    this.nodeBgEls = new Map();
    this.lastTrace = null;
    this.lastInferTrace = null;
    this._animRaf = null;

    this._bindEvents();
    this.rebuild();
  }

  _bindEvents() {
    this.svg.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      this.zoom = Math.max(0.4, Math.min(3.0, this.zoom * factor));
      this._applyViewBox();
    }, { passive: false });

    this.svg.addEventListener("mousedown", (e) => {
      if (e.target === this.svg) {
        this.isPanning = true;
        this.lastPt = { x: e.clientX, y: e.clientY };
      }
    });
    window.addEventListener("mousemove", (e) => {
      if (!this.isPanning || !this.lastPt) return;
      const rect = this.svg.getBoundingClientRect();
      const dx = ((e.clientX - this.lastPt.x) / Math.max(rect.width, 1)) * (this.baseW / this.zoom);
      const dy = ((e.clientY - this.lastPt.y) / Math.max(rect.height, 1)) * (this.baseH / this.zoom);
      this.panX -= dx;
      this.panY -= dy;
      this.lastPt = { x: e.clientX, y: e.clientY };
      this._applyViewBox();
    });
    window.addEventListener("mouseup", () => {
      this.isPanning = false;
      this.lastPt = null;
    });

    new ResizeObserver(() => this._applyViewBox()).observe(this.svg);
  }

  fit() {
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this._applyViewBox();
  }

  setLocked(locked) {
    this.locked = locked;
  }

  setIODims(inDim, outDim) {
    if (this.inputDim !== inDim || this.outputDim !== outDim) {
      this.inputDim = inDim;
      this.outputDim = outDim;
      this.weights = null;
      this.selected = null;
      this.rebuild();
    }
  }

  setArchitecture(layers, inDim, outDim) {
    this.layers = layers.map((l) => ({ neurons: l.neurons, activation: l.activation }));
    this.inputDim = inDim;
    this.outputDim = outDim;
    this.weights = null;
    this.selected = null;
    this.rebuild();
  }

  addLayer() {
    if (this.locked || this.layers.length >= 6) return;
    this.layers.push({ neurons: 4, activation: "ReLU" });
    this.weights = null;
    this.selected = null;
    this.rebuild();
    this.onChange(this.layers);
  }

  removeLayer() {
    if (this.locked || this.layers.length === 0) return;
    this.layers.pop();
    this.weights = null;
    this.selected = null;
    this.rebuild();
    this.onChange(this.layers);
  }

  updateWeights(weights) {
    this.weights = weights;
    this._applyStyles();
  }

  _calcParams() {
    const dims = [this.inputDim, ...this.layers.map((l) => l.neurons), this.outputDim];
    let total = 0;
    for (let i = 0; i < dims.length - 1; i++) {
      total += dims[i] * dims[i + 1] + dims[i + 1];
    }
    return total;
  }

  _el(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== null) el.textContent = text;
    return el;
  }

  rebuild() {
    this.svg.innerHTML = "";
    this.edgeEls.clear();
    this.nodeEls.clear();
    this.nodeLabelEls.clear();
    this.nodeBgEls.clear();
    this.paramsEl.textContent = `Params: ${this._calcParams()} | Layers: ${this.layers.length}`;

    const dims = [this.inputDim, ...this.layers.map((l) => l.neurons), this.outputDim];
    const numCols = dims.length;
    const colSpacing = 170;
    const rowSpacing = 34;
    const maxN = Math.max(...dims);
    const totalH = Math.max(210, (maxN - 1) * rowSpacing);

    this.minX = -105;
    this.baseW = (numCols - 1) * colSpacing + 165;
    this.minY = -totalH * 0.5 - 74;
    this.baseH = totalH + 108;

    const gEdges = this._el("g");
    const gAnim = this._el("g");
    const gNodes = this._el("g");
    const gLabels = this._el("g");
    const gControls = this._el("g");
    this.gAnim = gAnim;
    this.svg.append(gEdges, gAnim, gNodes, gLabels, gControls);

    const positions = dims.map((cnt, cIdx) => {
      const x = cIdx * colSpacing;
      const colH = (cnt - 1) * rowSpacing;
      const y0 = -colH * 0.5;
      return Array.from({ length: cnt }, (_, r) => [x, y0 + r * rowSpacing]);
    });

    // Связи
    for (let lIdx = 0; lIdx < numCols - 1; lIdx++) {
      const src = positions[lIdx];
      const dst = positions[lIdx + 1];
      for (let i = 0; i < src.length; i++) {
        for (let j = 0; j < dst.length; j++) {
          const line = this._el("line", {
            x1: src[i][0],
            y1: src[i][1],
            x2: dst[j][0],
            y2: dst[j][1],
            stroke: "#444",
            "stroke-width": 1,
          });
          gEdges.appendChild(line);
          this.edgeEls.set(`${lIdx}:${i}:${j}`, line);
        }
      }
    }

    // Нейроны
    positions.forEach((pts, cIdx) => {
      const color = cIdx === 0 ? "#00e5ff" : cIdx === numCols - 1 ? "#ff4d6d" : "#d4d4d4";
      pts.forEach(([x, y], nIdx) => {
        const circle = this._el("circle", {
          cx: x,
          cy: y,
          r: 10.5,
          fill: "#000000",
          stroke: color,
          "stroke-width": 1.6,
          style: "cursor:pointer",
        });
        circle.addEventListener("click", (e) => {
          e.stopPropagation();
          if (this.selected && this.selected.col === cIdx && this.selected.idx === nIdx) {
            this.selected = null;
          } else {
            this.selected = { col: cIdx, idx: nIdx };
          }
          this._applyStyles();
        });
        gNodes.appendChild(circle);
        this.nodeEls.set(`${cIdx}:${nIdx}`, { el: circle, baseColor: color, x, y });

        // Тёмная плашка-подложка слева от нейрона для высокого контраста
        const bg = this._el("rect", {
          x: x - 12,
          y: y - 16,
          width: 0,
          height: 14,
          rx: 3,
          fill: "rgba(6, 8, 12, 0.92)",
          stroke: "#2b303a",
          "stroke-width": 0.8,
          visibility: "hidden",
        });
        gLabels.appendChild(bg);
        this.nodeBgEls.set(`${cIdx}:${nIdx}`, { el: bg, x, y });

        // Динамическая подпись значения/градиента/знака слева от нейрона
        const lbl = this._el("text", {
          x: x - 16,
          y: y - 6,
          "text-anchor": "end",
          fill: "#ffffff",
          "font-size": 9.5,
          "font-weight": 700,
          "font-family": "monospace",
        });
        gLabels.appendChild(lbl);
        this.nodeLabelEls.set(`${cIdx}:${nIdx}`, lbl);

        if (cIdx === 0) {
          gNodes.appendChild(this._el("text", { x: x - 28, y: y + 4, fill: "#7a7a7a", "font-size": 10, "font-family": "monospace" }, `x${nIdx + 1}`));
        } else if (cIdx === numCols - 1) {
          gNodes.appendChild(this._el("text", { x: x + 16, y: y + 4, fill: "#7a7a7a", "font-size": 10, "font-family": "monospace" }, `c${nIdx}`));
        }
      });
    });

    // Заголовки и кнопки слоёв
    const topY = -totalH * 0.5 - 56;
    dims.forEach((cnt, cIdx) => {
      const x = cIdx * colSpacing;
      const title = cIdx === 0 ? `INPUT (${cnt})` : cIdx === numCols - 1 ? `OUTPUT (${cnt})` : `H${cIdx} (${cnt})`;
      const col = cIdx === 0 ? "#00e5ff" : cIdx === numCols - 1 ? "#ff4d6d" : "#f0f0f0";
      gControls.appendChild(this._el("text", {
        x, y: topY, fill: col, "text-anchor": "middle", "font-size": 10, "font-weight": 700, "font-family": "monospace",
      }, title));

      if (cIdx > 0 && cIdx < numCols - 1) {
        const hIdx = cIdx - 1;
        const spec = this.layers[hIdx];
        this._makeBtn(gControls, x - 34, topY + 8, 18, 17, "−", "#f0f0f0", () => this._changeNeurons(hIdx, -1));
        this._makeBtn(gControls, x + 16, topY + 8, 18, 17, "+", "#f0f0f0", () => this._changeNeurons(hIdx, 1));
        this._makeBtn(gControls, x - 34, topY + 28, 68, 17, spec.activation, "#00e5ff", () => this._cycleAct(hIdx));
      }
    });

    this._applyViewBox();
    this._applyStyles();
  }

  _makeBtn(parent, x, y, w, h, text, color, onClick) {
    const g = this._el("g", { style: "cursor:pointer" });
    const rect = this._el("rect", { x, y, width: w, height: h, rx: 2, fill: "#070707", stroke: "#2c2c2c", "stroke-width": 1 });
    const lbl = this._el("text", { x: x + w / 2, y: y + h / 2 + 3.5, fill: color, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, "font-family": "monospace" }, text);
    g.append(rect, lbl);
    g.addEventListener("mouseenter", () => rect.setAttribute("stroke", color));
    g.addEventListener("mouseleave", () => rect.setAttribute("stroke", "#2c2c2c"));
    g.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
    parent.appendChild(g);
  }

  _changeNeurons(hIdx, delta) {
    if (this.locked) return;
    const next = Math.max(1, Math.min(20, this.layers[hIdx].neurons + delta));
    if (next !== this.layers[hIdx].neurons) {
      this.layers[hIdx].neurons = next;
      this.weights = null;
      this.selected = null;
      this.rebuild();
      this.onChange(this.layers);
    }
  }

  _cycleAct(hIdx) {
    if (this.locked) return;
    const cur = this.layers[hIdx].activation;
    const i = ACTIVATION_NAMES.indexOf(cur);
    this.layers[hIdx].activation = ACTIVATION_NAMES[(i + 1) % ACTIVATION_NAMES.length];
    this.rebuild();
    this.onChange(this.layers);
  }

  _applyViewBox() {
    const vw = this.baseW / this.zoom;
    const vh = this.baseH / this.zoom;
    const cx = this.minX + this.baseW * 0.5 + this.panX;
    const cy = this.minY + this.baseH * 0.5 + this.panY;
    this.svg.setAttribute("viewBox", `${cx - vw * 0.5} ${cy - vh * 0.5} ${vw} ${vh}`);
  }

  clearTraces() {
    if (this._animRaf) {
      cancelAnimationFrame(this._animRaf);
      this._animRaf = null;
    }
    if (this.gAnim) this.gAnim.innerHTML = "";
    this.lastTrace = null;
    this.lastInferTrace = null;
    this._renderNodeLabels();
    this._applyStyles();
  }

  showSlowInfer(trace) {
    if (this._animRaf) {
      cancelAnimationFrame(this._animRaf);
      this._animRaf = null;
    }
    this.gAnim.innerHTML = "";
    this.lastTrace = null;
    this.lastInferTrace = trace;
    this._renderNodeLabels();
    this._applyStyles();
  }

  animateSlowTrain(trace) {
    if (this._animRaf) {
      cancelAnimationFrame(this._animRaf);
      this._animRaf = null;
    }
    this.lastInferTrace = null;
    this.lastTrace = trace;
    this._renderNodeLabels();

    // Создаём анимированные градиентные импульсы от выхода ко входу (backprop)
    this.gAnim.innerHTML = "";
    const pulses = [];
    const nLayers = trace.grad_w.length;

    for (let lIdx = nLayers - 1; lIdx >= 0; lIdx--) {
      const gradMat = trace.grad_w[lIdx];
      for (let j = 0; j < gradMat.length; j++) {
        for (let i = 0; i < gradMat[j].length; i++) {
          const baseLine = this.edgeEls.get(`${lIdx}:${i}:${j}`);
          if (!baseLine) continue;
          const gw = gradMat[j][i];
          const dw = -trace.lr * gw; // знак реального сдвига веса
          const mag = Math.min(1, Math.abs(gw) * 4);
          if (mag < 0.02) continue;

          const x1 = parseFloat(baseLine.getAttribute("x1"));
          const y1 = parseFloat(baseLine.getAttribute("y1"));
          const x2 = parseFloat(baseLine.getAttribute("x2"));
          const y2 = parseFloat(baseLine.getAttribute("y2"));
          const len = Math.hypot(x2 - x1, y2 - y1) || 1;

          // Направление backprop: от (x2, y2) к (x1, y1)
          const animLine = this._el("line", {
            x1: x2,
            y1: y2,
            x2: x1,
            y2: y1,
            stroke: dw >= 0 ? "#00ff88" : "#ff4d6d",
            "stroke-width": (1.2 + 2.4 * mag).toFixed(2),
            "stroke-dasharray": `10 ${len.toFixed(1)}`,
            "stroke-dashoffset": "0",
            "stroke-opacity": "0.95",
          });
          this.gAnim.appendChild(animLine);
          pulses.push({
            el: animLine,
            len,
            layerOffset: (nLayers - 1 - lIdx) * 0.25,
          });
        }
      }
    }

    const startTs = performance.now();
    const duration = 950;
    const tick = (now) => {
      const t = (now - startTs) / duration;
      if (t >= 1.0) {
        this.gAnim.innerHTML = "";
        this._animRaf = null;
        this.updateWeights(trace.w_after);
        return;
      }
      for (const p of pulses) {
        const localT = Math.max(0, Math.min(1, (t - p.layerOffset) / 0.65));
        if (localT <= 0 || localT >= 1) {
          p.el.setAttribute("stroke-opacity", "0");
        } else {
          p.el.setAttribute("stroke-opacity", (1 - Math.abs(localT - 0.5) * 1.4).toFixed(2));
          p.el.setAttribute("stroke-dashoffset", (-localT * p.len).toFixed(1));
        }
      }
      this._animRaf = requestAnimationFrame(tick);
    };
    this._animRaf = requestAnimationFrame(tick);
  }

  _setBadgeText(key, spans) {
    const lbl = this.nodeLabelEls.get(key);
    const bgInfo = this.nodeBgEls.get(key);
    if (!lbl || !bgInfo) return;
    lbl.innerHTML = "";
    if (!spans || !spans.length) {
      bgInfo.el.setAttribute("visibility", "hidden");
      return;
    }
    let totalChars = 0;
    for (const [text, color] of spans) {
      const ts = this._el("tspan", { fill: color }, text);
      lbl.appendChild(ts);
      totalChars += text.length;
    }
    const w = Math.max(26, totalChars * 5.9 + 8);
    bgInfo.el.setAttribute("width", w.toFixed(1));
    bgInfo.el.setAttribute("x", (bgInfo.x - 12 - w).toFixed(1));
    bgInfo.el.setAttribute("y", (bgInfo.y - 16).toFixed(1));
    bgInfo.el.setAttribute("visibility", "visible");
  }

  _renderNodeLabels() {
    for (const key of this.nodeLabelEls.keys()) {
      const [c, n] = key.split(":").map(Number);
      if (this.lastTrace) {
        const aVal = this.lastTrace.activations?.[c]?.[n];
        if (c === 0) {
          if (aVal !== undefined) {
            this._setBadgeText(key, [[`${aVal >= 0 ? "+" : ""}${aVal.toFixed(2)}`, "#00e5ff"]]);
          } else {
            this._setBadgeText(key, null);
          }
        } else {
          const lIdx = c - 1;
          const dVal = this.lastTrace.deltas?.[lIdx]?.[n];
          const wRow = this.lastTrace.w_after?.[lIdx]?.[n];
          const gRow = this.lastTrace.grad_w?.[lIdx]?.[n];
          let avgDw = 0;
          if (gRow && gRow.length) {
            avgDw = gRow.reduce((s, v) => s + (-this.lastTrace.lr * v), 0) / gRow.length;
          }
          const wMean = wRow && wRow.length ? wRow.reduce((s, v) => s + v, 0) / wRow.length : 0;
          const sign = avgDw >= 0 ? "(+)" : "(−)";
          const signCol = avgDw >= 0 ? "#00ff88" : "#ff5c7a";
          const spans = [
            [`w̄${wMean >= 0 ? "+" : ""}${wMean.toFixed(2)} `, "#ffffff"],
            [sign, signCol],
          ];
          if (dVal !== undefined) {
            spans.push([` δ${dVal >= 0 ? "+" : ""}${dVal.toFixed(2)}`, "#ffd166"]);
          }
          this._setBadgeText(key, spans);
        }
      } else if (this.lastInferTrace) {
        const aVal = this.lastInferTrace.activations?.[c]?.[n];
        if (c === this.lastInferTrace.activations.length - 1) {
          const p = this.lastInferTrace.probs?.[n] ?? 0;
          this._setBadgeText(key, [[`${(p * 100).toFixed(1)}%`, "#00ff88"]]);
        } else if (aVal !== undefined) {
          this._setBadgeText(key, [[`a=${aVal >= 0 ? "+" : ""}${aVal.toFixed(2)}`, "#00e5ff"]]);
        } else {
          this._setBadgeText(key, null);
        }
      } else {
        this._setBadgeText(key, null);
      }
    }
  }

  _applyStyles() {
    for (const [key, { el, baseColor }] of this.nodeEls.entries()) {
      const [c, n] = key.split(":").map(Number);
      const active = this.selected && this.selected.col === c && this.selected.idx === n;
      el.setAttribute("stroke", active ? "#ffffff" : baseColor);
      el.setAttribute("stroke-width", active ? "2.4" : "1.6");
      el.setAttribute("fill", active ? "#1a1a1a" : "#000000");
    }

    const selWeights = [];
    for (const [key, line] of this.edgeEls.entries()) {
      const [lIdx, i, j] = key.split(":").map(Number);
      let wVal = null;
      if (this.weights && this.weights[lIdx] && this.weights[lIdx][j]) {
        wVal = this.weights[lIdx][j][i];
      }
      const isSel = this.selected && (
        (lIdx === this.selected.col && i === this.selected.idx) ||
        (lIdx + 1 === this.selected.col && j === this.selected.idx)
      );
      if (isSel && wVal !== null) selWeights.push(wVal);

      if (wVal === null) {
        line.setAttribute("stroke", isSel ? "rgba(255,255,255,0.75)" : "rgba(200,200,200,0.22)");
        line.setAttribute("stroke-width", isSel ? "1.6" : "0.8");
      } else {
        const mag = Math.min(1, Math.abs(wVal) / 2);
        const alpha = this.selected ? (isSel ? 0.92 : 0.07) : (0.14 + 0.8 * mag);
        const rgb = wVal >= 0 ? "0,229,255" : "255,77,109";
        line.setAttribute("stroke", `rgba(${rgb},${alpha.toFixed(2)})`);
        line.setAttribute("stroke-width", (this.selected && !isSel) ? "0.5" : (0.7 + 2.1 * mag).toFixed(2));
      }
    }

    if (this.selected) {
      if (selWeights.length) {
        const signed = selWeights.slice(0, 6).map((w) => `${w >= 0 ? "+" : ""}${w.toFixed(3)}`).join(" ");
        const more = selWeights.length > 6 ? ` …(+${selWeights.length - 6})` : "";
        this.inspectorEl.textContent = `Нейрон L${this.selected.col}:N${this.selected.idx} | Веса: ${signed}${more}`;
      } else {
        this.inspectorEl.textContent = `Нейрон L${this.selected.col}:N${this.selected.idx}`;
      }
    } else if (this.lastTrace) {
      this.inspectorEl.textContent = `Slow Train: loss=${this.lastTrace.loss.toFixed(4)} | зелёный (+) / красный (−) градиент у нейронов`;
    } else if (this.lastInferTrace) {
      const pStr = this.lastInferTrace.probs.map((p, i) => `C${i}:${(p * 100).toFixed(1)}%`).join(" ");
      this.inspectorEl.textContent = `Slow Infer: x=(${this.lastInferTrace.sample_x[0].toFixed(2)}, ${this.lastInferTrace.sample_x[1].toFixed(2)}) → ${pStr}`;
    } else {
      this.inspectorEl.textContent = "Кликните по нейрону для просмотра связей • Колесо мыши: зум";
    }
  }
}
