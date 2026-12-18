// Живые графики Loss и Accuracy на абсолютно чёрном фоне

export class MetricsCharts {
  constructor(lossCanvas, accCanvas) {
    this.lossCanvas = lossCanvas;
    this.accCanvas = accCanvas;
    this.trLoss = [];
    this.teLoss = [];
    this.trAcc = [];
    this.teAcc = [];
    new ResizeObserver(() => this.draw()).observe(lossCanvas.parentElement);
  }

  reset() {
    this.trLoss = [];
    this.teLoss = [];
    this.trAcc = [];
    this.teAcc = [];
    this.draw();
  }

  push(trL, teL, trA, teA) {
    this.trLoss.push(trL);
    this.teLoss.push(teL);
    this.trAcc.push(trA);
    this.teAcc.push(teA);
    this.draw();
  }

  draw() {
    this._drawOne(this.lossCanvas, "LOSS", "Train", "#00e5ff", "Test", "#ffb703", this.trLoss, this.teLoss, null);
    this._drawOne(this.accCanvas, "ACCURACY", "Train", "#00ff88", "Test", "#ff4d6d", this.trAcc, this.teAcc, [0, 1]);
  }

  _drawOne(canvas, title, nameA, colA, nameB, colB, dataA, dataB, fixedRange) {
    const parent = canvas.parentElement;
    const w = Math.max(180, Math.floor((parent.clientWidth - 10) / 2));
    const h = Math.max(95, parent.clientHeight - 4);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#181818";
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

    const padL = 36, padR = 10, padT = 22, padB = 10;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);

    ctx.font = "bold 10px monospace";
    ctx.fillStyle = "#7a7a7a";
    ctx.fillText(title, 8, 14);
    ctx.fillStyle = colA;
    ctx.fillText(`● ${nameA}`, w - 110, 14);
    ctx.fillStyle = colB;
    ctx.fillText(`● ${nameB}`, w - 55, 14);

    let yMin = 0, yMax = 1;
    if (fixedRange) {
      [yMin, yMax] = fixedRange;
    } else if (dataA.length || dataB.length) {
      yMax = Math.max(0.05, ...dataA, ...dataB) * 1.1;
    }

    ctx.font = "9px monospace";
    for (let i = 0; i < 3; i++) {
      const frac = i / 2;
      const yy = padT + ph * (1 - frac);
      ctx.strokeStyle = "#141414";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(padL + pw, yy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#555555";
      ctx.fillText((yMin + (yMax - yMin) * frac).toFixed(2), 4, yy + 3);
    }

    const drawSeries = (vals, color) => {
      if (vals.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      const span = Math.max(yMax - yMin, 1e-6);
      vals.forEach((v, idx) => {
        const x = padL + (idx / (vals.length - 1)) * pw;
        const ny = Math.max(0, Math.min(1, (v - yMin) / span));
        const y = padT + ph * (1 - ny);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    drawSeries(dataA, colA);
    drawSeries(dataB, colB);
  }
}
