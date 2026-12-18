(() => {
  const namespace = "http://www.w3.org/2000/svg";
  const milliseconds = new Intl.NumberFormat("ru-RU", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
    useGrouping: false,
  });
  const percent = new Intl.NumberFormat("ru-RU", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  // Exact values drive the geometry; only printed labels are rounded.
  const upscaler = [
    { date: "23.09", name: "4.0.2", detail: "FP16 → нативный INT8", before: 12.7, after: 5.57 },
    { date: "11.10", name: "4.1.1 Lossy", detail: "Оптимизация первого порта", before: 5.162, after: 3.001 },
    { date: "25.10", name: "4.1.2 Lite", detail: "Оптимизация PRE и POST", before: 2.97, after: 2.70 },
    { date: "02.11", name: "v3.0 / Смена модели", detail: "4.0.2 INT8 → 4.1.2 Lite", before: 5.483, after: 2.778 },
    { date: "25.11", name: "v4.0 / Lite Lossy", detail: "Среднее за полный цикл", before: 2.410, after: 1.886 },
    { date: "25.11", name: "v4.2 / Lite Lossy", detail: "Медиана за полный цикл", before: 2.137, after: 2.086 },
  ];

  function put(parent, tag, attributes, content) {
    const element = document.createElementNS(namespace, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (content !== undefined) element.textContent = content;
    parent.appendChild(element);
    return element;
  }

  function label(parent, x, y, value, size, style = "", anchor = "start", weight = 400) {
    return put(parent, "text", {
      x, y, class: style, "font-size": size, "text-anchor": anchor, "font-weight": weight,
    }, value);
  }

  function line(parent, x1, y1, x2, y2, stroke, width, dash) {
    const attributes = { x1, y1, x2, y2, stroke, "stroke-width": width };
    if (dash) attributes["stroke-dasharray"] = dash;
    return put(parent, "line", attributes);
  }

  function printGrain() {
    const canvas = document.createElement("canvas");
    canvas.width = 288;
    canvas.height = 288;
    const context = canvas.getContext("2d");
    const tile = context.createImageData(canvas.width, canvas.height);
    let seed = 412;
    for (let offset = 0; offset < tile.data.length; offset += 4) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      const value = (seed & 256) ? 255 : 5;
      tile.data[offset] = value;
      tile.data[offset + 1] = value;
      tile.data[offset + 2] = value;
      tile.data[offset + 3] = (seed >>> 27) % 11;
    }
    context.putImageData(tile, 0, 0);
    document.getElementById("grain").setAttribute("href", canvas.toDataURL());
  }

  function printFsr() {
    const grid = document.getElementById("fsr-grid");
    const rows = document.getElementById("fsr-rows");
    const startX = 495;
    const width = 329;
    const maxPercent = 60;
    for (const tick of [0, 20, 40, 60]) {
      const x = startX + tick * width / maxPercent;
      label(grid, x, 641, `${tick}%`, 13.5, "mono muted", "middle");
      line(grid, x, 651, x, 964, "#bfc5bd", tick === 0 ? 1 : 0.85, tick === 0 ? null : "2 5");
    }

    upscaler.forEach((sample, index) => {
      const y = 670 + index * 55;
      const saved = (1 - sample.after / sample.before) * 100;
      const length = width * saved / maxPercent;
      label(rows, 54, y + 7, sample.date, 20, "mono");
      label(rows, 165, y + 1, sample.name, 23.5, "", "start", 500);
      label(rows, 165, y + 22, sample.detail, 16.5, "muted");
      put(rows, "rect", { x: startX, y: y - 7, width: length, height: 16, fill: "url(#bar-ink)" });
      line(rows, startX + length, y - 9, startX + length, y + 11, "#202ac1", 2);
      label(rows, startX + length + 10, y + 9, `${percent.format(saved)}%`, 18, "mono blue");
      label(rows, 1015, y + 10, milliseconds.format(sample.before), 26, "mono muted", "end");
      label(rows, 1146, y + 10, milliseconds.format(sample.after), 26, "mono", "end");
      if (index < upscaler.length - 1) {
        line(rows, 54, y + 32, 1146, y + 32, "#d4d8ce", 0.8);
      }
    });
  }

  function printAnr() {
    const chart = document.getElementById("anr-chart");
    const beforeX = 769;
    const afterX = 971;
    const mapY = (ms) => 1381 - (ms - 3) * 57;
    line(chart, beforeX, 1233, beforeX, 1400, "#a7ada6", 1, "2 5");
    line(chart, afterX, 1233, afterX, 1400, "#a7ada6", 1, "2 5");

    const modes = [
      { mode: "3×", before: 5.07, after: 4.69, reduction: 7.5, color: "#202629", marker: "diamond" },
      { mode: "2×", before: 3.42, after: 3.18, reduction: 7.1, color: "#2935d8", marker: "disc" },
    ];
    for (const sample of modes) {
      const y1 = mapY(sample.before);
      const y2 = mapY(sample.after);
      const colorClass = sample.marker === "disc" ? "blue" : "";
      label(chart, 607, y1 + 8, sample.mode, 33, colorClass);
      line(chart, beforeX, y1, afterX, y2, sample.color, 3.25);
      for (const [x, y, value, filled] of [[beforeX, y1, sample.before, false], [afterX, y2, sample.after, true]]) {
        const fill = filled ? sample.color : "#f6f6ef";
        if (sample.marker === "disc") {
          put(chart, "circle", { cx: x, cy: y, r: 6.3, fill, stroke: sample.color, "stroke-width": 2.4 });
        } else {
          put(chart, "path", { d: `M${x} ${y - 7.5}l7.5 7.5-7.5 7.5-7.5-7.5z`, fill, stroke: sample.color, "stroke-width": 2.3 });
        }
        label(chart, x, y - 15, milliseconds.format(value), 21, `mono ${colorClass}`, "middle");
      }
      label(chart, 1146, y2 + 8, `−${percent.format(sample.reduction)}%`, 25, `${colorClass} numeric`, "end", 500);
    }
    label(chart, beforeX, 1419, "v4.1", 18, "mono muted", "middle");
    label(chart, afterX, 1419, "v4.2", 18, "mono", "middle");
  }

  printGrain();
  document.getElementById("chronograph").setAttribute("href", window.motionPlate());
  printFsr();
  printAnr();
  document.documentElement.dataset.ready = "true";
})();
