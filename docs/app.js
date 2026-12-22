// Project page demo: animates how a feature-aware space-filling curve is built.
// Data comes from demo_driver.py, run with Pyodide in a worker or precomputed in sample.js.
{
const $ = id => document.getElementById(id);
const clamp = x => Math.min(1, Math.max(0, x));
const ease = x => (x = clamp(x), x * x * (3 - 2 * x));
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---------------------------------------------------------------- colors
const STOPS = [[0,0,4],[31,12,72],[85,15,109],[136,34,106],[186,54,85],[227,89,51],[249,140,10],[249,201,50],[252,255,164]];
const RAMP = Array.from({ length: 256 }, (_, k) => {
  const t = k / 255 * (STOPS.length - 1), i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i;
  return STOPS[i].map((a, c) => Math.round(a + (STOPS[i + 1][c] - a) * f));
});
const rampCss = t => { const [r, g, b] = RAMP[Math.round(clamp(t) * 255)]; return `rgb(${r},${g},${b})`; };

// ---------------------------------------------------------------- phases
const PHASES = [
  { key: "input", name: "Input image", dur: 1.6,
    d: "The image at the chosen resolution. The curve will visit every pixel exactly once." },
  { key: "blocks", name: "Superblocks", dur: 1.8,
    d: "Pixels are aggregated into 2×2 superblocks with their mean color. Each superblock is a node of the grid graph, linked to its four neighbors." },
  { key: "split", name: "Chained bisection", dur: 8,
    d: "The largest region is split in two by connectivity-constrained Ward clustering. Both parts stay connected, and consecutive regions of the traversal stay adjacent. Color shows the position along the traversal." },
  { key: "tour", name: "Superblock traversal", dur: 3.2,
    d: "When every region is a single superblock, the traversal is a walk over neighboring superblocks, with branches at crossing points." },
  { key: "curve", name: "Feature-aware SFC", dur: 6.5,
    d: "Lookup tables thread the four pixels of each superblock along the traversal, so consecutive pixels are always neighbors. The strip shows the pixel colors in curve order." },
];
const HOLD = 1.2;
const TOTAL = PHASES.reduce((s, p) => s + p.dur, 0) + HOLD;
const STARTS = PHASES.map((_, i) => PHASES.slice(0, i).reduce((s, p) => s + p.dur, 0));

function phaseAt(t) {
  for (let i = PHASES.length - 1; i >= 0; i--) {
    if (t >= STARTS[i]) return { idx: i, p: clamp((t - STARTS[i]) / PHASES[i].dur) };
  }
  return { idx: 0, p: 0 };
}

// ---------------------------------------------------------------- data
function canvasOf(w, h, fill) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d"), img = g.createImageData(w, h);
  for (let k = 0; k < w * h; k++) {
    const [r, gg, b, a = 255] = fill(k);
    img.data.set([r, gg, b, a], k * 4);
  }
  g.putImageData(img, 0, 0);
  return c;
}

function prepare(r, original = null) {
  const H = r.height, W = r.width, bh = H / 2, bw = W / 2, px = r.pixels;
  const rgbAt = (i, j) => { const o = (i * W + j) * 3; return [px[o], px[o + 1], px[o + 2]]; };

  const blk = new Float32Array(bh * bw * 3);
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
    const o = ((i >> 1) * bw + (j >> 1)) * 3, c = rgbAt(i, j);
    for (let k = 0; k < 3; k++) blk[o + k] += c[k] / 4;
  }
  const nodeBlock = r.nodes.map(([i, j]) => i * bw + j);
  const snaps = r.snaps.map(s => {
    const grid = new Int32Array(bh * bw);
    s.label.forEach((l, n) => { grid[nodeBlock[n]] = l; });
    return { grid, seq: s.seq, R: s.seq.reduce((m, x) => Math.max(m, x), 0) + 1, cache: null };
  });
  const curve = r.curve;
  return {
    H, W, bh, bw, original, snaps,
    pix: canvasOf(W, H, k => rgbAt(Math.floor(k / W), k % W)),
    blocks: canvasOf(W, H, k => {
      const o = ((Math.floor(k / W) >> 1) * bw + ((k % W) >> 1)) * 3;
      return [blk[o], blk[o + 1], blk[o + 2]];
    }),
    strip: canvasOf(curve.length, 1, k => rgbAt(curve[k][0], curve[k][1])),
    tourPts: r.block_tour.map(([i, j]) => [j * 2 + 1, i * 2 + 1]),
    curvePts: curve.map(([i, j]) => [j + 0.5, i + 0.5]),
  };
}

// Fill canvas (one pixel per block, tour-order color) and region centroid path of a snapshot.
function snapLayers(D, k) {
  const S = D.snaps[k];
  if (S.cache) return S.cache;
  const sum = new Float64Array(S.R * 3);
  for (let b = 0; b < D.bh * D.bw; b++) {
    const l = S.grid[b];
    sum[l * 3] += (b % D.bw) * 2 + 1; sum[l * 3 + 1] += Math.floor(b / D.bw) * 2 + 1; sum[l * 3 + 2]++;
  }
  const fill = canvasOf(D.bw, D.bh, b => {
    const c = RAMP[S.R > 1 ? Math.round(S.grid[b] / (S.R - 1) * 255) : 128];
    return [c[0], c[1], c[2], 158];
  });
  const path = S.seq.map(l => [sum[l * 3] / sum[l * 3 + 2], sum[l * 3 + 1] / sum[l * 3 + 2]]);
  return (S.cache = { fill, path });
}

// ---------------------------------------------------------------- drawing
function grid(g, D, step, alpha, u) {
  if (alpha <= 0.01) return;
  g.save();
  g.strokeStyle = `rgba(255,255,255,${alpha})`;
  g.lineWidth = u;
  g.beginPath();
  for (let x = step; x < D.W; x += step) { g.moveTo(x, 0); g.lineTo(x, D.H); }
  for (let y = step; y < D.H; y += step) { g.moveTo(0, y); g.lineTo(D.W, y); }
  g.stroke();
  g.restore();
}

function boundaries(g, D, S, u) {
  g.beginPath();
  for (let i = 0; i < D.bh; i++) for (let j = 0; j < D.bw; j++) {
    const l = S.grid[i * D.bw + j];
    if (j + 1 < D.bw && S.grid[i * D.bw + j + 1] !== l) { g.moveTo(j * 2 + 2, i * 2); g.lineTo(j * 2 + 2, i * 2 + 2); }
    if (i + 1 < D.bh && S.grid[(i + 1) * D.bw + j] !== l) { g.moveTo(j * 2, i * 2 + 2); g.lineTo(j * 2 + 2, i * 2 + 2); }
  }
  g.lineCap = "square";
  g.strokeStyle = "rgba(0,0,0,.55)"; g.lineWidth = 3.2 * u; g.stroke();
  g.strokeStyle = "#fff"; g.lineWidth = 1.5 * u; g.stroke();
}

function polyline(g, pts, upto) {
  g.beginPath();
  const n = Math.floor(upto);
  pts.slice(0, n + 1).forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y)));
  if (n + 1 < pts.length && upto > n) {
    const [x0, y0] = pts[n], [x1, y1] = pts[n + 1], f = upto - n;
    g.lineTo(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
  }
}

function headAt(pts, upto) {
  const n = Math.min(pts.length - 1, Math.floor(upto)), f = upto - n;
  if (n + 1 >= pts.length) return pts[n];
  return [pts[n][0] + (pts[n + 1][0] - pts[n][0]) * f, pts[n][1] + (pts[n + 1][1] - pts[n][1]) * f];
}

function dot(g, [x, y], r, fill, u) {
  g.beginPath(); g.arc(x, y, r, 0, 7);
  g.fillStyle = fill; g.fill();
  g.lineWidth = 1.2 * u; g.strokeStyle = "#000"; g.stroke();
}

// Block tour: white track and a tour-order gradient, drawn up to fraction frac.
function tourPath(g, D, frac, u) {
  const pts = D.tourPts, upto = frac * (pts.length - 1);
  g.lineJoin = g.lineCap = "round";
  polyline(g, pts, upto);
  g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 6.5 * u; g.stroke();
  g.lineWidth = 2.6 * u;
  const n = Math.ceil(upto);
  for (let k = 0; k < n && k + 1 < pts.length; k++) {
    const f = Math.min(1, upto - k);
    g.beginPath(); g.moveTo(...pts[k]);
    g.lineTo(pts[k][0] + (pts[k + 1][0] - pts[k][0]) * f, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * f);
    g.strokeStyle = rampCss(k / Math.max(1, pts.length - 2)); g.stroke();
  }
  dot(g, pts[0], 3.2 * u, rampCss(0), u);
  if (upto > 0) dot(g, headAt(pts, upto), 3.6 * u, rampCss(frac), u);
}

function render(g, D, t, cw, dpr) {
  const { idx, p } = phaseAt(t), key = PHASES[idx].key, s = cw / D.W, u = 1 / s;
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, g.canvas.width, g.canvas.height);
  g.setTransform(dpr * s, 0, 0, dpr * s, 0, 0);
  g.imageSmoothingEnabled = false;
  g.globalAlpha = 1;

  if (key === "input") {
    if (D.original) {
      g.imageSmoothingEnabled = true;
      g.drawImage(D.original, 0, 0, D.W, D.H);
      g.imageSmoothingEnabled = false;
      g.globalAlpha = ease((p - 0.35) / 0.45);
    }
    g.drawImage(D.pix, 0, 0);
    g.globalAlpha = 1;
    if (D.W <= 64) grid(g, D, 1, 0.16 * ease((p - 0.55) / 0.45), u);
  } else if (key === "blocks") {
    g.drawImage(D.pix, 0, 0);
    g.globalAlpha = ease(p / 0.7);
    g.drawImage(D.blocks, 0, 0);
    g.globalAlpha = 1;
    if (D.W <= 64) grid(g, D, 1, 0.16 * (1 - ease(p / 0.5)), u);
    grid(g, D, 2, 0.3 * ease(p), u);
  } else if (key === "split") {
    const k = Math.round((D.snaps.length - 1) * p ** 1.8);
    const S = D.snaps[k], L = snapLayers(D, k);
    g.drawImage(D.blocks, 0, 0);
    g.globalAlpha = ease(p / 0.06);
    g.drawImage(L.fill, 0, 0, D.W, D.H);
    g.globalAlpha = 1;
    boundaries(g, D, S, u);
    if (S.R > 1) {
      g.lineJoin = g.lineCap = "round";
      polyline(g, L.path, L.path.length - 1);
      g.strokeStyle = "rgba(0,0,0,.6)"; g.lineWidth = 4.4 * u; g.stroke();
      g.strokeStyle = "#fff"; g.lineWidth = 2 * u; g.stroke();
      if (S.R <= 80) L.path.forEach(q => dot(g, q, 2.4 * u, "#fff", u));
    }
  } else if (key === "tour") {
    const L = snapLayers(D, D.snaps.length - 1);
    g.drawImage(D.blocks, 0, 0);
    g.globalAlpha = 1 - ease(p / 0.35);
    g.drawImage(L.fill, 0, 0, D.W, D.H);
    g.globalAlpha = 1;
    tourPath(g, D, ease(p / 0.92), u);
  } else {
    const q = clamp((t - STARTS[idx]) / PHASES[idx].dur);
    g.drawImage(D.blocks, 0, 0);
    g.globalAlpha = ease(q / 0.15);
    g.drawImage(D.pix, 0, 0);
    g.globalAlpha = 0.45 * (1 - ease(q / 0.4));
    tourPath(g, D, 1, u);
    g.globalAlpha = 1;
    const pts = D.curvePts, upto = ease(q) * (pts.length - 1);
    g.lineJoin = g.lineCap = "round";
    polyline(g, pts, upto);
    g.strokeStyle = "rgba(0,0,0,.6)"; g.lineWidth = Math.min(2.8 * u, 0.5); g.stroke();
    g.strokeStyle = "#fff"; g.lineWidth = Math.min(1.3 * u, 0.24); g.stroke();
    if (q < 1) dot(g, headAt(pts, upto), Math.min(3.6 * u, 0.6), "#F28322", u);
  }
  return { idx, p };
}

// ---------------------------------------------------------------- stage, strip, player
const stage = $("stage"), sg = stage.getContext("2d");
const strip = $("strip"), stg = strip.getContext("2d");
let D = null, T = 0, playing = false, speed = 1, cssW = 0, dpr = 1, lastFrame = 0, stageVisible = false, autoplayPending = false;

function layout() {
  if (!D) return;
  dpr = window.devicePixelRatio || 1;
  const box = $("drop").clientWidth, maxH = Math.min(window.innerHeight * 0.66, 760);
  let w = box, h = w * D.H / D.W;
  if (h > maxH) { h = maxH; w = h * D.W / D.H; }
  cssW = w;
  stage.style.width = w + "px"; stage.style.height = h + "px";
  stage.width = Math.round(w * dpr); stage.height = Math.round(h * dpr);
  strip.width = Math.round(strip.clientWidth * dpr); strip.height = Math.round(38 * dpr);
  draw();
}

function drawStrip(frac) {
  stg.setTransform(1, 0, 0, 1, 0, 0);
  stg.fillStyle = "#ececf0"; stg.fillRect(0, 0, strip.width, strip.height);
  const n = D.curvePts.length, m = Math.floor(frac * n);
  if (m > 0) {
    stg.imageSmoothingEnabled = false;
    stg.drawImage(D.strip, 0, 0, m, 1, 0, 0, strip.width * m / n, strip.height);
  }
  if (frac > 0 && frac < 1) {
    stg.fillStyle = "#F28322"; stg.fillRect(strip.width * frac - dpr, 0, 2 * dpr, strip.height);
  }
}

const phaseList = $("phases");
phaseList.innerHTML = PHASES.map((p, i) =>
  `<li><button data-i="${i}"><span class="dot"></span><b>${p.name}</b><span class="d">${p.d}</span><span class="bar"></span></button></li>`).join("");
const items = [...phaseList.children];

// Only the active phase shows its description. Reserve room for the longest one so the
// controls below the list do not move when the phase changes.
let phaseWidth = 0;
function reservePhaseHeight() {
  const w = phaseList.clientWidth;
  if (!w || w === phaseWidth) return;
  phaseWidth = w;
  const on = items.map(li => li.classList.contains("on"));
  phaseList.style.minHeight = "";
  let h = 0;
  items.forEach((li, i) => {
    items.forEach((other, j) => other.classList.toggle("on", i === j));
    h = Math.max(h, phaseList.offsetHeight);
  });
  items.forEach((li, i) => li.classList.toggle("on", on[i]));
  phaseList.style.minHeight = h + "px";
}
new ResizeObserver(reservePhaseHeight).observe(phaseList);
document.fonts?.ready.then(() => { phaseWidth = 0; reservePhaseHeight(); });

function draw() {
  if (!D) return;
  const { idx, p } = render(sg, D, T, cssW, dpr);
  const curveFrac = idx === 4 ? ease(clamp((T - STARTS[4]) / PHASES[4].dur)) : 0;
  drawStrip(curveFrac);
  items.forEach((li, i) => {
    li.classList.toggle("on", i === idx);
    li.classList.toggle("done", i < idx);
    li.querySelector(".bar").style.width = i === idx ? (p * 100).toFixed(1) + "%" : "0";
  });
  $("scrub").value = Math.round(T / TOTAL * 1000);
}

function setPlaying(on) {
  playing = on;
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("playicon").innerHTML = on ? '<path d="M7 5h4v14H7zM13 5h4v14h-4z"/>' : '<path d="M8 5v14l11-7z"/>';
  if (on) { lastFrame = performance.now(); requestAnimationFrame(tick); }
}

function tick(now) {
  if (!playing) return;
  T = Math.min(TOTAL, T + (now - lastFrame) / 1000 * speed);
  lastFrame = now;
  draw();
  if (T >= TOTAL) setPlaying(false); else requestAnimationFrame(tick);
}

$("play").onclick = () => { if (T >= TOTAL) T = 0; setPlaying(!playing); };
$("scrub").oninput = e => { T = e.target.value / 1000 * TOTAL; draw(); };
const SPEEDS = [0.5, 1, 2, 4];
$("speed").onclick = e => {
  speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
  e.currentTarget.textContent = speed + "×";
};
phaseList.onclick = e => {
  const b = e.target.closest("button");
  if (!b) return;
  T = STARTS[+b.dataset.i];
  draw();
  if (!reduceMotion) setPlaying(true);
};

function show(result, original) {
  D = prepare(result, original);
  layout();
  if (reduceMotion) { T = TOTAL; draw(); setPlaying(false); }
  else { T = 0; draw(); autoplayPending = !stageVisible; setPlaying(stageVisible); }
}

const ro = new ResizeObserver(layout);
ro.observe($("drop"));

// Pause as soon as the animation starts to leave the screen. The stage counts as fully
// visible when it shows as much of itself as the window can hold. A new curve that is
// computed while the stage is off screen starts playing when the stage comes into view.
new IntersectionObserver(([e]) => {
  const full = Math.min(e.boundingClientRect.height, innerHeight);
  stageVisible = e.isIntersecting && e.intersectionRect.height >= full * 0.97;
  if (!stageVisible && playing) setPlaying(false);
  else if (stageVisible && autoplayPending) { autoplayPending = false; setPlaying(true); }
}, { threshold: Array.from({ length: 41 }, (_, i) => i / 40) }).observe($("drop"));

// ---------------------------------------------------------------- sources
function fromRgb(rgb, w, h) {
  return canvasOf(w, h, k => [rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]]);
}

function painted(draw) {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  draw(c.getContext("2d"));
  return c;
}

const SOURCES = [
  { id: "terrace", name: "Terrace", canvas: fromRgb(SAMPLE.pixels, SAMPLE.width, SAMPLE.height), pixelArt: true },
  { id: "blobs", name: "Blobs", canvas: painted(g => {
    g.fillStyle = "#1d3b5a"; g.fillRect(0, 0, 256, 256);
    [[70, 80, 60, "#f2c14e"], [180, 150, 75, "#e4572e"], [90, 190, 45, "#76b041"], [200, 60, 35, "#f7f7f2"]]
      .forEach(([x, y, r, c]) => { g.fillStyle = c; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); });
  }) },
  { id: "rings", name: "Rings", canvas: painted(g => {
    for (let r = 180; r > 0; r -= 22) {
      g.fillStyle = `hsl(${(r * 2.1) % 360} 70% ${35 + (r % 44)}%)`;
      g.beginPath(); g.arc(128, 128, r, 0, 7); g.fill();
    }
  }) },
];
let source = SOURCES[0];

const samplesEl = $("samples");
samplesEl.innerHTML = SOURCES.map(s =>
  `<button data-id="${s.id}" aria-label="Sample: ${s.name}"><canvas width="96" height="96"></canvas><span>${s.name}</span></button>`).join("");
[...samplesEl.children].forEach((b, i) => {
  const c = b.querySelector("canvas"), g = c.getContext("2d"), src = SOURCES[i].canvas;
  const sc = Math.max(96 / src.width, 96 / src.height);
  g.imageSmoothingEnabled = !SOURCES[i].pixelArt;
  g.drawImage(src, (96 - src.width * sc) / 2, (96 - src.height * sc) / 2, src.width * sc, src.height * sc);
});
function markSource() {
  [...samplesEl.children].forEach(b => b.classList.toggle("on", b.dataset.id === source.id));
  showRes();
}
samplesEl.onclick = e => {
  const b = e.target.closest("button");
  if (!b) return;
  source = SOURCES.find(s => s.id === b.dataset.id);
  markSource();
  compute();
};

// Downscale src so its longest side is n (both sides even), in halving steps for quality.
function rasterize(src, n) {
  const sw = src.naturalWidth || src.width, sh = src.naturalHeight || src.height;
  const sc = n / Math.max(sw, sh);
  const W = Math.max(4, Math.round(sw * sc / 2) * 2), H = Math.max(4, Math.round(sh * sc / 2) * 2);
  let cur = src, cw = sw, ch = sh;
  while (cw / 2 >= W * 1.5 && ch / 2 >= H * 1.5) {
    const c = document.createElement("canvas");
    c.width = Math.round(cw / 2); c.height = Math.round(ch / 2);
    const g = c.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(cur, 0, 0, c.width, c.height);
    cur = c; cw = c.width; ch = c.height;
  }
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(cur, 0, 0, W, H);
  const rgba = g.getImageData(0, 0, W, H).data, rgb = new Uint8Array(W * H * 3);
  for (let k = 0; k < W * H; k++) rgb.set([rgba[k * 4], rgba[k * 4 + 1], rgba[k * 4 + 2]], k * 3);
  return { W, H, rgb };
}

// ---------------------------------------------------------------- controls
const resEl = $("res"), blendEl = $("blend");
const showBlend = () => { $("blendout").textContent = Number(blendEl.value).toFixed(2); };
blendEl.oninput = showBlend;
showBlend();
const showRes = () => {
  const src = source.canvas, n = +resEl.value;
  const sw = src.naturalWidth || src.width, sh = src.naturalHeight || src.height, sc = n / Math.max(sw, sh);
  $("resout").textContent = `${Math.max(4, Math.round(sw * sc / 2) * 2)} × ${Math.max(4, Math.round(sh * sc / 2) * 2)}`;
};
resEl.oninput = showRes;
markSource();
$("run").onclick = () => compute();

const statusEl = $("status");
const say = (text, err = false) => { statusEl.textContent = text; statusEl.classList.toggle("err", err); };
const overlay = (text) => {
  $("overlay").classList.toggle("on", !!text);
  if (text) $("overlaytext").textContent = text;
};

function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) { say("That file is not an image.", true); return; }
  const img = new Image();
  img.onload = () => {
    source = { id: "upload", name: file.name, canvas: img, original: img };
    markSource();
    compute();
  };
  img.onerror = () => say("Could not read that image.", true);
  img.src = URL.createObjectURL(file);
}
$("file").onchange = e => loadFile(e.target.files[0]);
const drop = $("drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("drag"); };
drop.ondragleave = () => drop.classList.remove("drag");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("drag"); loadFile(e.dataTransfer.files[0]); };

// ---------------------------------------------------------------- python worker
// Runs the package with Pyodide off the main thread. The worker is made from
// this source through a blob: URL, so the page also works when opened from
// disk (browsers refuse worker files on file:// pages).
// In:  {type: "init", base, sources} then {type: "run", id, pixels, height, width, blend}
// Out: {type: "status", text} | {type: "ready"} | {type: "result", id, json} | {type: "error", id, text}
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/";
const WORKER_SRC = `
const say = text => postMessage({ type: "status", text });
async function init(base, sources) {
  importScripts(base + "pyodide.js");
  say("Loading Python runtime…");
  const py = await loadPyodide({ indexURL: base });
  say("Loading NumPy…");
  await py.loadPackage("numpy");
  say("Loading the linearization package…");
  py.FS.mkdirTree("/home/pyodide/feature_aware_space_filling_curves");
  for (const [path, text] of Object.entries(sources)) py.FS.writeFile("/home/pyodide/" + path, text);
  await py.runPythonAsync("import sys; sys.path.insert(0, '/home/pyodide'); import demo_driver");
  postMessage({ type: "ready" });
  return py;
}
let ready = null;
onmessage = async ({ data }) => {
  if (data.type === "init") {
    ready = init(data.base, data.sources);
    ready.catch(err => postMessage({ type: "error", id: null, text: String(err) }));
    return;
  }
  if (data.type !== "run") return;
  try {
    const py = await ready;
    py.globals.set("_args", py.toPy([Array.from(data.pixels), data.height, data.width, data.blend]));
    const json = await py.runPythonAsync("demo_driver.run(*_args)");
    postMessage({ type: "result", id: data.id, json });
  } catch (err) {
    postMessage({ type: "error", id: data.id, text: String(err.message || err) });
  }
};`;

let worker = null, workerReady = false, jobId = 0, workerStatus = "";
function startWorker() {
  if (worker) return;
  try {
    worker = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" })));
    worker.postMessage({ type: "init", base: PYODIDE, sources: self.PY_SOURCES });
  } catch (err) {
    say("This browser cannot start the Python worker: " + err.message, true);
    return;
  }
  say("Loading the Python runtime in the background…");
  worker.onmessage = ({ data }) => {
    if (data.type === "status") {
      workerStatus = data.text;
      say(data.text);
      if ($("overlay").classList.contains("on")) overlay(data.text);
    } else if (data.type === "ready") {
      workerReady = true;
      say("");
    } else if (data.type === "result" && data.id === jobId) {
      overlay(null);
      $("run").disabled = false;
      say("Done in " + ((performance.now() - jobStart) / 1000).toFixed(1) + " s.");
      show(JSON.parse(data.json), source.original || (source.pixelArt ? null : source.canvas));
    } else if (data.type === "error" && (data.id === jobId || data.id === null)) {
      overlay(null);
      $("run").disabled = false;
      say("Error: " + data.text, true);
    }
  };
  worker.onerror = e => { overlay(null); $("run").disabled = false; say("The Python worker failed to load: " + (e.message || "unknown error"), true); };
}

let jobStart = 0;
function compute() {
  const n = +resEl.value, blend = +blendEl.value;
  const { W, H, rgb } = rasterize(source.canvas, n);
  if (source.id === "terrace" && W === SAMPLE.width && H === SAMPLE.height && blend === 0.2) {
    show(SAMPLE, null);
    say("Precomputed result for the terrace sample.");
    return;
  }
  startWorker();
  if (!worker) return;
  setPlaying(false);
  jobId++;
  jobStart = performance.now();
  $("run").disabled = true;
  overlay(workerReady ? "Computing the curve in Python…" : (workerStatus || "Loading the Python runtime…") + " (first run only)");
  worker.postMessage({ type: "run", id: jobId, pixels: rgb, height: H, width: W, blend });
}

show(SAMPLE, null);
say("Showing the precomputed terrace sample.");
setTimeout(startWorker, 1500);
}
