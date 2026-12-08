// The widget's value is JSON [[x, y] x4], normalized, ordered TL TR BR BL.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "PhotoFinishPerspectiveCorrect";
const FULL = [[0, 0], [1, 0], [1, 1], [0, 1]];
const HIT = 16; // handle hit radius, CSS px
const LOUPE = 130; // loupe diameter, CSS px
const ZOOM = 4;

function parse(v) {
  try {
    const p = typeof v === "string" && v.trim() ? JSON.parse(v) : FULL;
    if (Array.isArray(p) && p.length === 4 && p.every((q) => q.length === 2 && q.every(Number.isFinite))) {
      return p.map((q) => [q[0], q[1]]);
    }
  } catch {}
  return FULL.map((q) => [...q]);
}

const serialize = (pts) => JSON.stringify(pts.map(([x, y]) => [+x.toFixed(5), +y.toFixed(5)]));

function homography(quad) {
  const src = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const A = [];
  src.forEach(([x, y], i) => {
    const [u, v] = quad[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  });
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    if (Math.abs(A[c][c]) < 1e-12) return null;
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 9; k++) A[r][k] -= f * A[c][k];
    }
  }
  const h = A.map((row, i) => row[8] / row[i]);
  return (x, y) => {
    const w = h[6] * x + h[7] * y + 1;
    return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
  };
}

// A line-for-line port of perspective.py, so that the live preview has exactly the size that the server will
// produce. Crop coordinates downstream depend on the two agreeing.

function pyRound(x) { // rounds halves to the even neighbor, like Python's round()
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}

// "5:4 (4x5, 8x10)" -> 1.25; "auto (average ...)" -> "edges"; "auto (recover ...)" -> null
function aspectSpec(label) {
  const m = /^(\d+):(\d+)/.exec(label ?? "");
  if (m) return +m[1] / +m[2];
  return /average/.test(label ?? "") ? "edges" : null;
}

function orderCorners(pts) {
  const cx = pts.reduce((s, p) => s + p[0], 0) / 4;
  const cy = pts.reduce((s, p) => s + p[1], 0) / 4;
  const s = [...pts].sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
  let tl = 0;
  for (let i = 1; i < 4; i++) if (s[i][0] + s[i][1] < s[tl][0] + s[tl][1]) tl = i;
  return [...s.slice(tl), ...s.slice(0, tl)];
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function recoverAspect(quad, W, H) {
  const cx = W / 2, cy = H / 2;
  const [tl, tr, br, bl] = quad.map((p) => [p[0] - cx, p[1] - cy, 1]);
  const [m1, m2, m3, m4] = [tl, tr, bl, br];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const c14 = cross(m1, m4);
  const k2 = dot(c14, m3) / dot(cross(m2, m4), m3);
  const k3 = dot(c14, m2) / dot(cross(m3, m4), m2);
  const n2 = [0, 1, 2].map((i) => k2 * m2[i] - m1[i]);
  const n3 = [0, 1, 2].map((i) => k3 * m3[i] - m1[i]);
  const affine = Math.sqrt((n2[0] ** 2 + n2[1] ** 2) / Math.max(n3[0] ** 2 + n3[1] ** 2, 1e-12));
  const denom = n2[2] * n3[2];
  const diag = Math.hypot(W, H);
  if (Math.abs(denom) > 1e-9) {
    const f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / denom;
    if (f2 > 0 && 0.3 * diag < Math.sqrt(f2) && Math.sqrt(f2) < 6 * diag) {
      return Math.sqrt((n2[0] ** 2 + n2[1] ** 2 + f2 * n2[2] ** 2) / (n3[0] ** 2 + n3[1] ** 2 + f2 * n3[2] ** 2));
    }
  }
  return affine;
}

function outputGeometry(corners, W, H, aspectLabel, aspectLabels, margin) {
  const quad = orderCorners(corners).map(([x, y]) => [x * W, y * H]);
  const [tl, tr, br, bl] = quad;
  const wEdges = (dist(tl, tr) + dist(bl, br)) / 2;
  const hEdges = (dist(tl, bl) + dist(tr, br)) / 2;
  const spec = aspectSpec(aspectLabel);
  let ratio;
  if (spec === null) {
    ratio = recoverAspect(quad, W, H);
    const longShort = Math.max(ratio, 1 / ratio);
    const stds = aspectLabels.map(aspectSpec).filter((v) => typeof v === "number");
    const std = stds.reduce((best, v) => (Math.abs(Math.log(longShort / v)) < Math.abs(Math.log(longShort / best)) ? v : best), stds[0]);
    if (Math.abs(longShort / std - 1) <= 0.025) ratio = ratio >= 1 ? std : 1 / std;
  } else if (spec === "edges") {
    ratio = wEdges / hEdges;
  } else {
    ratio = wEdges >= hEdges ? spec : 1 / spec;
  }
  const area = Math.max(dist(tl, tr), dist(bl, br)) * Math.max(dist(tl, bl), dist(tr, br));
  const w = Math.max(8, pyRound(Math.sqrt(area * ratio) * (1 + 2 * margin)));
  const h = Math.max(8, pyRound(Math.sqrt(area / ratio) * (1 + 2 * margin)));
  return { quad, w, h };
}

function renderPreview(img, geo, margin) {
  const W = img.naturalWidth, H = img.naturalHeight;
  const src = document.createElement("canvas");
  src.width = W; src.height = H;
  const sctx = src.getContext("2d", { willReadFrequently: true });
  sctx.drawImage(img, 0, 0);
  const sd = sctx.getImageData(0, 0, W, H).data;
  const map = homography(geo.quad);
  if (!map) return null;
  const out = document.createElement("canvas");
  out.width = geo.w; out.height = geo.h;
  const octx = out.getContext("2d");
  const od = octx.createImageData(geo.w, geo.h);
  const d = od.data;
  const span = 1 + 2 * margin;
  for (let j = 0; j < geo.h; j++) {
    const v = (j + 0.5) / geo.h * span - margin;
    for (let i = 0; i < geo.w; i++) {
      const u = (i + 0.5) / geo.w * span - margin;
      let [x, y] = map(u, v);
      x = Math.min(W - 1, Math.max(0, x - 0.5));
      y = Math.min(H - 1, Math.max(0, y - 0.5));
      const x0 = x | 0, y0 = y | 0, x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
      const fx = x - x0, fy = y - y0;
      const a = (y0 * W + x0) * 4, b = (y0 * W + x1) * 4, c = (y1 * W + x0) * 4, e = (y1 * W + x1) * 4;
      const o = (j * geo.w + i) * 4;
      for (let k = 0; k < 3; k++) {
        const top = sd[a + k] + (sd[b + k] - sd[a + k]) * fx;
        const bot = sd[c + k] + (sd[e + k] - sd[c + k]) * fx;
        d[o + k] = top + (bot - top) * fy;
      }
      d[o + 3] = 255;
    }
  }
  octx.putImageData(od, 0, 0);
  return out;
}

// The frontend's node-output store, which the core crop widget reads its image from
function outputStore() {
  const el = document.querySelector("#vue-app") ?? [...document.body.children].find((e) => e.__vue_app__);
  return el?.__vue_app__?.config?.globalProperties?.$pinia?._s?.get("nodeOutput") ?? null;
}

function sourceUrl(node) {
  const slot = node.inputs?.findIndex((i) => i.name === "image") ?? -1;
  const src = slot >= 0 ? node.getInputNode?.(slot) : null;
  if (!src) return null;
  if (src.imgs?.[0]?.src) return src.imgs[0].src;
  const out = app.nodeOutputs?.[String(src.id)]?.images?.[0];
  if (out) {
    return api.apiURL(`/view?filename=${encodeURIComponent(out.filename)}&type=${out.type}&subfolder=${encodeURIComponent(out.subfolder ?? "")}`);
  }
  const w = src.widgets?.find((x) => x.name === "image" && typeof x.value === "string" && x.value);
  if (w) {
    let name = w.value.replace(/\s*\[(input|output|temp)\]$/, "");
    const type = (w.value.match(/\[(input|output|temp)\]$/) ?? [, "input"])[1];
    let subfolder = "";
    const cut = name.lastIndexOf("/");
    if (cut >= 0) {
      subfolder = name.slice(0, cut);
      name = name.slice(cut + 1);
    }
    return api.apiURL(`/view?filename=${encodeURIComponent(name)}&type=${type}&subfolder=${encodeURIComponent(subfolder)}`);
  }
  return null;
}

function createEditor(node, inputName) {
  let pts = FULL.map((q) => [...q]);
  let img = null;
  let url = null;
  let drag = -1;
  let hover = -1;
  let layout = { x: 0, y: 0, w: 1, h: 1 };

  const root = document.createElement("div");
  root.style.cssText = "display:flex;flex-direction:column;gap:4px;width:100%;height:100%;min-height:260px;";
  const box = document.createElement("div");
  box.style.cssText = "position:relative;flex:1;min-height:220px;background:#141414;border-radius:6px;overflow:hidden;touch-action:none;";
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;cursor:crosshair;";
  const msg = document.createElement("div");
  msg.style.cssText = "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:16px;text-align:center;color:#999;font:12px sans-serif;pointer-events:none;";
  msg.textContent = "Connect a Load Image node to place the corners.";
  box.append(canvas, msg);
  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;font:11px sans-serif;color:#999;";
  const hint = document.createElement("span");
  hint.textContent = "Drag the handles onto the print's corners";
  const reset = document.createElement("button");
  reset.textContent = "Reset";
  reset.title = "Put the handles back on the frame corners";
  reset.style.cssText = "padding:2px 10px;font:11px sans-serif;color:#ddd;background:#2a2a2a;border:1px solid #555;border-radius:4px;cursor:pointer;";
  bar.append(hint, reset);
  root.append(box, bar);

  const commit = () => {
    widget.callback?.(widget.value);
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
  };

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const cw = box.clientWidth, ch = box.clientHeight;
    if (!cw || !ch) return;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    msg.style.display = img ? "none" : "flex";
    if (!img) return;

    const pad = 12;
    const s = Math.min((cw - 2 * pad) / img.naturalWidth, (ch - 2 * pad) / img.naturalHeight);
    layout = { w: img.naturalWidth * s, h: img.naturalHeight * s };
    layout.x = (cw - layout.w) / 2;
    layout.y = (ch - layout.h) / 2;
    ctx.drawImage(img, layout.x, layout.y, layout.w, layout.h);

    const P = pts.map(([x, y]) => [layout.x + x * layout.w, layout.y + y * layout.h]);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, cw, ch);
    ctx.moveTo(...P[0]);
    for (let i = 3; i >= 0; i--) ctx.lineTo(...P[i]);
    ctx.closePath();
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.fill("evenodd");
    ctx.restore();

    const H = homography(P);
    if (H) {
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.lineWidth = 1;
      for (const t of [1 / 3, 2 / 3]) {
        ctx.beginPath(); ctx.moveTo(...H(t, 0)); ctx.lineTo(...H(t, 1)); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(...H(0, t)); ctx.lineTo(...H(1, t)); ctx.stroke();
      }
    }
    // a dark line under the light one, so the outline shows on any photo
    for (const [color, width] of [["rgba(0,0,0,0.7)", 3], ["#4fc3f7", 1.5]]) {
      ctx.beginPath();
      ctx.moveTo(...P[0]);
      for (let i = 1; i < 4; i++) ctx.lineTo(...P[i]);
      ctx.closePath();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
    P.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, i === drag || i === hover ? 8 : 6, 0, Math.PI * 2);
      ctx.fillStyle = i === drag ? "#4fc3f7" : "rgba(255,255,255,0.9)";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(0,0,0,0.8)";
      ctx.stroke();
    });

    if (drag >= 0) drawLoupe(ctx, P[drag], pts[drag], cw, ch);
  }

  function drawLoupe(ctx, [px, py], [nx, ny], cw, ch) {
    // the corner farthest from the handle, so the loupe never covers it
    const lx = px < cw / 2 ? cw - LOUPE - 8 : 8;
    const ly = py < ch / 2 ? ch - LOUPE - 8 : 8;
    const r = LOUPE / 2;
    const srcSize = (LOUPE / ZOOM) / layout.w * img.naturalWidth;
    ctx.save();
    ctx.beginPath();
    ctx.arc(lx + r, ly + r, r, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = "#000";
    ctx.fillRect(lx, ly, LOUPE, LOUPE);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, nx * img.naturalWidth - srcSize / 2, ny * img.naturalHeight - srcSize / 2, srcSize, srcSize,
      lx, ly, LOUPE, LOUPE);
    ctx.strokeStyle = "#4fc3f7";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(lx + r, ly); ctx.lineTo(lx + r, ly + LOUPE);
    ctx.moveTo(lx, ly + r); ctx.lineTo(lx + LOUPE, ly + r);
    ctx.stroke();
    ctx.restore();
    ctx.beginPath();
    ctx.arc(lx + r, ly + r, r, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255,255,255,0.8)";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  const local = (e) => {
    const r = canvas.getBoundingClientRect();
    // maps client px to canvas CSS px, since the node may be zoomed
    return [(e.clientX - r.left) * (box.clientWidth / r.width), (e.clientY - r.top) * (box.clientHeight / r.height)];
  };
  const nearest = ([mx, my]) => {
    let best = -1, bd = HIT;
    pts.forEach(([x, y], i) => {
      const d = Math.hypot(layout.x + x * layout.w - mx, layout.y + y * layout.h - my);
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  };
  const stop = (e) => { e.stopPropagation(); e.preventDefault(); };

  canvas.addEventListener("pointerdown", (e) => {
    if (!img || e.button !== 0) return;
    const i = nearest(local(e));
    if (i < 0) return;
    stop(e);
    drag = i;
    try { canvas.setPointerCapture(e.pointerId); } catch {}
    draw();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!img) return;
    const m = local(e);
    if (drag >= 0) {
      stop(e);
      pts[drag] = [
        Math.min(1, Math.max(0, (m[0] - layout.x) / layout.w)),
        Math.min(1, Math.max(0, (m[1] - layout.y) / layout.h)),
      ];
      draw();
      return;
    }
    const h = nearest(m);
    if (h !== hover) { hover = h; canvas.style.cursor = h >= 0 ? "grab" : "crosshair"; draw(); }
  });
  const end = (e) => {
    if (drag < 0) return;
    stop(e);
    drag = -1;
    draw();
    commit();
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  // keep the graph from starting a node drag when a handle is grabbed
  canvas.addEventListener("mousedown", (e) => { if (nearest(local(e)) >= 0) e.stopPropagation(); });
  reset.addEventListener("pointerdown", (e) => e.stopPropagation());
  reset.addEventListener("click", (e) => {
    e.stopPropagation();
    pts = FULL.map((q) => [...q]);
    draw();
    commit();
  });

  const widget = node.addDOMWidget(inputName, "PHOTOFINISH_CORNER_PIN", root, {
    getValue: () => serialize(pts),
    setValue: (v) => { pts = parse(v); draw(); },
    getMinHeight: () => 280,
    hideOnZoom: false,
  });

  // The rectified image is published as this node's output (uploaded to temp/, like Load Image's
  // file) so the next node, the crop, shows it before anything runs. Outputs, unlike live
  // previews, respect hideOutputImages, so this node doesn't show it twice. Re-rendered when
  // the image, corners, aspect or margin change; re-published if a run cleared it.
  const token = Math.random().toString(36).slice(2, 8);
  let previewSig = null;
  let previewFile = null;
  let inFlight = false;
  // a server restart empties temp/: upload the preview again
  const onReconnect = () => { previewSig = null; };
  api.addEventListener("reconnected", onReconnect);
  async function syncPreview() {
    const store = outputStore();
    if (!store || !img || drag >= 0 || inFlight) return;
    const aspectW = node.widgets?.find((w) => w.name === "aspect_ratio");
    const marginW = node.widgets?.find((w) => w.name === "margin");
    const margin = Number(marginW?.value) || 0;
    const corners = JSON.parse(serialize(pts)); // the exact values that the server will get
    const sig = `${url}|${JSON.stringify(corners)}|${aspectW?.value}|${margin}`;
    if (sig === previewSig) {
      const cur = store.getNodeOutputs?.(node)?.images?.[0];
      if (previewFile && cur?.filename !== previewFile.filename) store.setNodeOutputImages(node, [previewFile]);
      return;
    }
    inFlight = true;
    try {
      const labels = aspectW?.options?.values ?? [];
      const geo = outputGeometry(corners, img.naturalWidth, img.naturalHeight, aspectW?.value, labels, margin);
      const canvas = renderPreview(img, geo, margin);
      if (!canvas) return;
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
      const body = new FormData();
      body.append("image", new File([blob], `cornerpin_${token}_${node.id}.jpg`, { type: "image/jpeg" }));
      body.append("type", "temp");
      body.append("subfolder", "photofinish");
      body.append("overwrite", "true");
      const resp = await api.fetchApi("/upload/image", { method: "POST", body });
      if (resp.status !== 200) return;
      const f = await resp.json();
      previewFile = { filename: f.name, subfolder: f.subfolder ?? "photofinish", type: "temp" };
      previewSig = sig;
      store.setNodeOutputImages(node, [previewFile]);
    } finally {
      inFlight = false;
    }
  }

  // follow the source image as it changes (new file picked, new run)
  const timer = setInterval(() => {
    if (!box.isConnected && !node.graph) { clearInterval(timer); return; }
    const u = sourceUrl(node);
    if (u !== url) {
      url = u;
      if (!u) { img = null; draw(); return; }
      const next = new Image();
      next.crossOrigin = "anonymous";
      next.onload = () => { if (url === u) { img = next; draw(); } };
      next.src = u;
      return;
    }
    syncPreview().catch((err) => console.warn("[PhotoFinish] corner pin preview:", err));
  }, 400);
  new ResizeObserver(draw).observe(box);
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    clearInterval(timer);
    api.removeEventListener("reconnected", onReconnect);
    return onRemoved?.apply(this, arguments);
  };
  return widget;
}

app.registerExtension({
  name: "PhotoFinish.CornerPin",
  getCustomWidgets() {
    return {
      PHOTOFINISH_CORNER_PIN(node, inputName) {
        return { widget: createEditor(node, inputName) };
      },
    };
  },
  nodeCreated(node) {
    if (node.constructor?.comfyClass !== NODE) return;
    node.hideOutputImages = true; // the preview is for the next node; the editor already shows the photo
    const [w, h] = node.size;
    node.setSize([Math.max(w, 360), Math.max(h, 520)]);
  },
});
