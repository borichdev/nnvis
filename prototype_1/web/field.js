// 2D-поле визуализации решений и живого инференса под курсором

const CLASS_RGB = [
  [0, 229, 255],
  [255, 77, 109],
  [0, 255, 136],
];

export class DecisionField {
  constructor(canvas, onProbe, onPinPoint = null) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onProbe = onProbe;
    this.onPinPoint = onPinPoint;

    this.dataset = null;
    this.heatmapCanvas = document.createElement("canvas");
    this.hasHeatmap = false;
    this.hoverXY = null;
    this.hoverProbs = null;
    this.pinnedXY = null;

    this._bindEvents();
    this.draw();
  }

  _bindEvents() {
    this.canvas.addEventListener("mousemove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (this.canvas.width / Math.max(rect.width, 1));
      const py = (e.clientY - rect.top) * (this.canvas.height / Math.max(rect.height, 1));
      const plot = this._plotRect();
      if (px >= plot.x && px <= plot.x + plot.s && py >= plot.y && py <= plot.y + plot.s) {
        const x = -1.05 + ((px - plot.x) / plot.s) * 2.1;
        const y = 1.05 - ((py - plot.y) / plot.s) * 2.1;
        this.hoverXY = [x, y];
        const res = this.onProbe(x, y);
        if (res && typeof res.then === "function") {
          res.then((probs) => {
            if (this.hoverXY && this.hoverXY[0] === x && this.hoverXY[1] === y) {
              this.hoverProbs = probs;
              this.draw();
            }
          });
        } else {
          this.hoverProbs = res;
        }
      } else {
        this.hoverXY = null;
        this.hoverProbs = null;
      }
      this.draw();
    });
    this.canvas.addEventListener("mouseleave", () => {
      this.hoverXY = null;
      this.hoverProbs = null;
      this.draw();
    });
    this.canvas.addEventListener("click", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (this.canvas.width / Math.max(rect.width, 1));
      const py = (e.clientY - rect.top) * (this.canvas.height / Math.max(rect.height, 1));
      const plot = this._plotRect();
      if (px >= plot.x && px <= plot.x + plot.s && py >= plot.y && py <= plot.y + plot.s) {
        const x = -1.05 + ((px - plot.x) / plot.s) * 2.1;
        const y = 1.05 - ((py - plot.y) / plot.s) * 2.1;
        this.pinnedXY = [x, y];
        this.draw();
        if (this.onPinPoint) this.onPinPoint(x, y);
      }
    });
    this.canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      this.pinnedXY = null;
      this.draw();
      if (this.onPinPoint) this.onPinPoint(null, null);
    });
    new ResizeObserver(() => this._resize()).observe(this.canvas.parentElement);
  }

  _resize() {
    const parent = this.canvas.parentElement;
    const w = Math.max(220, parent.clientWidth - 16);
    const h = Math.max(220, parent.clientHeight - 36);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.draw();
    }
  }

  _plotRect() {
    const s = Math.max(40, Math.min(this.canvas.width, this.canvas.height) - 24);
    return {
      x: (this.canvas.width - s) * 0.5,
      y: (this.canvas.height - s) * 0.5,
      s,
    };
  }

  setDataset(ds) {
    this.dataset = ds;
    this.draw();
  }

  setHeatmap(rgba, res) {
    this.heatmapCanvas.width = res;
    this.heatmapCanvas.height = res;
    const hctx = this.heatmapCanvas.getContext("2d");
    const imgData = new ImageData(rgba, res, res);
    hctx.putImageData(imgData, 0, 0);
    this.hasHeatmap = true;
    this.draw();
  }

  clearHeatmap() {
    this.hasHeatmap = false;
    this.draw();
  }

  draw() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, w, h);

    const p = this._plotRect();
    if (this.hasHeatmap) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.heatmapCanvas, p.x, p.y, p.s, p.s);
    } else {
      ctx.fillStyle = "#050505";
      ctx.fillRect(p.x, p.y, p.s, p.s);
    }

    ctx.strokeStyle = "#222222";
    ctx.lineWidth = 1;
    ctx.strokeRect(p.x, p.y, p.s, p.s);

    const toScreen = (x, y) => [
      p.x + ((x + 1.05) / 2.1) * p.s,
      p.y + ((1.05 - y) / 2.1) * p.s,
    ];

    // Оси
    const [cx, cy] = toScreen(0, 0);
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(p.x, cy); ctx.lineTo(p.x + p.s, cy);
    ctx.moveTo(cx, p.y); ctx.lineTo(cx, p.y + p.s);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.dataset) {
      // Train points (круги)
      this.dataset.XTrain.forEach(([x, y], i) => {
        const cls = this.dataset.yTrain[i] % CLASS_RGB.length;
        const [r, g, b] = CLASS_RGB[cls];
        const [sx, sy] = toScreen(x, y);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.strokeStyle = "#000000";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });

      // Test points (квадраты)
      this.dataset.XTest.forEach(([x, y], i) => {
        const cls = this.dataset.yTest[i] % CLASS_RGB.length;
        const [r, g, b] = CLASS_RGB[cls];
        const [sx, sy] = toScreen(x, y);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.1;
        ctx.fillRect(sx - 3.1, sy - 3.1, 6.2, 6.2);
        ctx.strokeRect(sx - 3.1, sy - 3.1, 6.2, 6.2);
      });
    }

    if (this.pinnedXY) {
      const [px0, py0] = this.pinnedXY;
      const [sx, sy] = toScreen(px0, py0);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sx, sy, 6.5, 0, Math.PI * 2);
      ctx.moveTo(sx - 10, sy); ctx.lineTo(sx + 10, sy);
      ctx.moveTo(sx, sy - 10); ctx.lineTo(sx, sy + 10);
      ctx.stroke();
    }

    if (this.hoverXY) {
      const [hx, hy] = this.hoverXY;
      const [sx, sy] = toScreen(hx, hy);
      ctx.strokeStyle = "rgba(255,255,255,0.45)";
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(p.x, sy); ctx.lineTo(p.x + p.s, sy);
      ctx.moveTo(sx, p.y); ctx.lineTo(sx, p.y + p.s);
      ctx.stroke();
      ctx.setLineDash([]);

      let txt = `(${hx.toFixed(2)}, ${hy.toFixed(2)})`;
      if (this.hoverProbs) {
        const ps = Array.from(this.hoverProbs).map((v, idx) => `C${idx}:${(v * 100).toFixed(0)}%`).join(" | ");
        txt += `  ${ps}`;
      }
      ctx.font = "11px monospace";
      ctx.fillStyle = "#f2f2f2";
      ctx.fillText(txt, p.x + 8, p.y + p.s - 10);
    }
  }
}
