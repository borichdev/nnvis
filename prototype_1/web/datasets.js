// Список паттернов и парсер пользовательских CSV/JSON таблиц

export const DATASET_PATTERNS = [
  "Spiral",
  "3-Spiral",
  "Circles",
  "Concentric Rings (3)",
  "Moons",
  "XOR",
  "Checkerboard",
  "Sine Wave",
  "Ring & Cross",
  "Blobs",
];

function detectDelimiter(text) {
  const sample = text.slice(0, 2048);
  const semi = (sample.match(/;/g) || []).length;
  const comma = (sample.match(/,/g) || []).length;
  const tab = (sample.match(/\t/g) || []).length;
  if (semi > comma && semi >= tab) return ";";
  if (tab > comma) return "\t";
  return ",";
}

export function inspectCsvText(text) {
  const delim = detectDelimiter(text);
  const rows = text
    .split(/\r?\n/)
    .map((line) => line.split(delim).map((c) => c.trim()))
    .filter((r) => r.some((c) => c.length > 0));
  if (!rows.length) throw new Error("CSV файл пуст.");

  const first = rows[0];
  const hasHeader = first.some((cell) => Number.isNaN(Number(cell.replace(",", "."))));
  const dataRows = hasHeader ? rows.slice(1) : rows;
  if (!dataRows.length) throw new Error("В CSV нет строк с данными.");

  const headers = hasHeader ? first : first.map((_, i) => `col_${i}`);
  const numericCols = [];
  for (let col = 0; col < headers.length; col++) {
    let ok = 0, checked = 0;
    for (const r of dataRows.slice(0, 30)) {
      if (col >= r.length) continue;
      const v = r[col].replace(",", ".");
      if (!v) continue;
      checked++;
      if (!Number.isNaN(Number(v))) ok++;
    }
    if (checked > 0 && ok / checked >= 0.7) numericCols.push(col);
  }
  return { headers, numericCols, rowCount: dataRows.length, rows };
}

export function loadCsvFromText(text, x1Col = 0, x2Col = 1, labelCol = -1) {
  const { rows } = inspectCsvText(text);
  const pts = [];
  const rawLabels = [];
  for (const r of rows) {
    const cl = labelCol < 0 ? r.length - 1 : labelCol;
    if (r.length < 3 || Math.max(x1Col, x2Col, cl) >= r.length) continue;
    const v1 = Number(r[x1Col].replace(",", "."));
    const v2 = Number(r[x2Col].replace(",", "."));
    const lbl = r[cl];
    if (Number.isNaN(v1) || Number.isNaN(v2) || !lbl) continue;
    pts.push([v1, v2]);
    rawLabels.push(lbl);
  }
  return finalizeCustom(pts, rawLabels);
}

export function loadJsonFromText(text) {
  const data = JSON.parse(text);
  if (!Array.isArray(data) || !data.length) throw new Error("JSON должен содержать непустой список.");
  const pts = [];
  const rawLabels = [];
  for (const item of data) {
    if (Array.isArray(item) && item.length >= 3) {
      pts.push([Number(item[0]), Number(item[1])]);
      rawLabels.push(String(item[2]));
    } else if (item && typeof item === "object") {
      const x1 = "x1" in item ? Number(item.x1) : Number(item.x?.[0]);
      const x2 = "x2" in item ? Number(item.x2) : Number(item.x?.[1]);
      const lbl = item.y ?? item.label ?? item.class;
      if (Number.isNaN(x1) || Number.isNaN(x2) || lbl === undefined) {
        throw new Error("Некорректный формат объекта JSON.");
      }
      pts.push([x1, x2]);
      rawLabels.push(String(lbl));
    }
  }
  return finalizeCustom(pts, rawLabels);
}

function finalizeCustom(pts, rawLabels) {
  if (pts.length < 4) throw new Error("Нужно минимум 4 корректные строки.");
  const unique = Array.from(new Set(rawLabels)).sort();
  if (unique.length < 2) throw new Error("Нужно минимум 2 разных класса.");
  if (unique.length > 3) throw new Error(`Поддерживается до 3 классов (найдено ${unique.length}).`);
  const map = new Map(unique.map((u, i) => [u, i]));
  return { pts, labels: rawLabels.map((l) => map.get(l)) };
}
