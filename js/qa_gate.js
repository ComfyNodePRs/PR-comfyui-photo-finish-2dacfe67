// Panel for "QA Gate" and "QA Video Gate" (which plays the clip instead): the incoming image (slider against the original), face scores, the text being
// checked, and two buttons. The widget's value is the approved fingerprint: Approve copies the
// fingerprint the server reported into it and queues the workflow again; the gate passes when they match.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "PhotoFinishQAGate";
const VIDEO_NODE = "PhotoFinishQAVideoGate";
const STATES = {
  idle: ["#3a3a3a", "Run the workflow; it stops here for your check."],
  waiting: ["#8a6212", "Waiting for your approval. Everything after this node is on hold."],
  approved: ["#2e6b3a", "Approved. The rest of the workflow runs from here."],
  auto: ["#2e5d6b", "Auto-approved: every face scored above the threshold."],
  running: ["#3a4a6b", "Queued. Everything before this node is cached, so only the new parts run."],
  override: ["#2e6b3a", "Using the image you loaded. The rest of the workflow runs from here."],
};

const viewUrl = (f) => f && api.apiURL(`/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder ?? "")}&type=${f.type ?? "temp"}`);
const faceColor = (s) => (s == null ? "#ddd" : s >= 0.8 ? "#3cc85a" : s >= 0.65 ? "#f0c828" : "#eb3c32");

function linkOf(id) {
  const links = app.graph.links;
  return links?.get ? links.get(id) : links?.[id];
}

// nearest node upstream with a seed widget: breadth-first, so a seed one hop away wins over one further back
function seededUpstream(node) {
  const seen = new Set([node.id]);
  let frontier = [node];
  while (frontier.length) {
    const next = [];
    for (const n of frontier) {
      for (const inp of n.inputs ?? []) {
        if (inp.link == null) continue;
        const src = app.graph.getNodeById(linkOf(inp.link)?.origin_id);
        if (!src || seen.has(src.id)) continue;
        seen.add(src.id);
        const w = src.widgets?.find((x) => x.name === "seed" || x.name === "noise_seed");
        const linked = w && src.inputs?.find((i) => i.name === w.name && i.link != null);
        if (w && !linked) return { node: src, widget: w };
        next.push(src);
      }
    }
    frontier = next;
  }
  return null;
}

async function queue() {
  const cmd = app.extensionManager?.command;
  if (cmd?.execute) await cmd.execute("Comfy.QueuePrompt");
  else await app.queuePrompt(0, 1);
}

function button(label, primary) {
  const b = document.createElement("button");
  b.textContent = label;
  Object.assign(b.style, {
    flex: "1", padding: "7px 8px", borderRadius: "6px", cursor: "pointer", fontSize: "12px", fontWeight: "600",
    border: "1px solid " + (primary ? "#3f8f55" : "#555"), background: primary ? "#2f7a45" : "#333", color: "#eee",
  });
  b.addEventListener("pointerdown", (e) => e.stopPropagation());
  return b;
}

function createPanel(node, inputName) {
  const isVideo = (node.comfyClass ?? node.constructor?.comfyClass) === VIDEO_NODE;
  let approved = "";
  let override = "";                                  // input-folder path of an image loaded with "Load image…"
  let info = null;
  let state = "idle";
  let split = 0.5;
  let imgs = { result: null, original: null };

  const root = document.createElement("div");
  Object.assign(root.style, { display: "flex", flexDirection: "column", gap: "6px", width: "100%", height: "100%",
                              boxSizing: "border-box", padding: "4px 2px", fontSize: "12px", color: "#ddd" });
  const banner = document.createElement("div");
  Object.assign(banner.style, { padding: "6px 8px", borderRadius: "6px", fontWeight: "600", lineHeight: "1.35" });
  const viewer = document.createElement("div");
  Object.assign(viewer.style, { position: "relative", flex: "1 1 auto", minHeight: "180px", background: "#111", borderRadius: "6px", overflow: "hidden" });
  const canvas = document.createElement("canvas");
  Object.assign(canvas.style, { position: "absolute", inset: "0", width: "100%", height: "100%", cursor: "ew-resize" });
  viewer.append(canvas);
  const player = document.createElement("video");
  Object.assign(player, { controls: true, loop: true, playsInline: true, preload: "auto" });
  Object.assign(player.style, { position: "absolute", inset: "0", width: "100%", height: "100%", objectFit: "contain", background: "#111" });
  for (const ev of ["pointerdown", "mousedown", "wheel", "dblclick"]) player.addEventListener(ev, (e) => e.stopPropagation(), { passive: ev === "wheel" });
  if (isVideo) { canvas.style.display = "none"; viewer.append(player); }
  const faces = document.createElement("div");
  faces.style.lineHeight = "1.4";
  const text = document.createElement("textarea");
  text.readOnly = true;
  Object.assign(text.style, { display: "none", height: "110px", resize: "vertical", background: "#1b1b1b", color: "#ccc",
                              border: "1px solid #444", borderRadius: "6px", padding: "6px", fontSize: "11px", fontFamily: "inherit" });
  text.addEventListener("pointerdown", (e) => e.stopPropagation());
  text.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
  const row = document.createElement("div");
  Object.assign(row.style, { display: "flex", gap: "6px" });
  const approveBtn = button("Approve & continue", true);
  const retryBtn = button("New seed & run", false);
  const loadBtn = button("Load image…", false);
  row.append(approveBtn, retryBtn);
  if (!isVideo) row.append(loadBtn);
  const picker = document.createElement("input");
  picker.type = "file";
  picker.accept = "image/png,image/jpeg,image/webp";
  picker.style.display = "none";
  const ovLine = document.createElement("div");
  Object.assign(ovLine.style, { display: "none", fontSize: "11px", color: "#9fd3a8" });
  const ovName = document.createElement("span");
  const ovClear = document.createElement("a");
  ovClear.textContent = "clear";
  Object.assign(ovClear.style, { marginLeft: "8px", color: "#bbb", cursor: "pointer", textDecoration: "underline" });
  ovClear.addEventListener("pointerdown", (e) => e.stopPropagation());
  ovLine.append(ovName, ovClear);
  const note = document.createElement("div");
  Object.assign(note.style, { color: "#999", fontSize: "11px", minHeight: "14px" });
  root.append(banner, viewer, faces, text, row, ovLine, note, picker);

  function draw() {
    if (isVideo) return;
    const r = viewer.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const res = imgs.result;
    if (!res) {
      ctx.fillStyle = "#666";
      ctx.font = `${12 * dpr}px sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText(info ? "loading…" : "no image yet", canvas.width / 2, canvas.height / 2);
      return;
    }
    const k = Math.min(canvas.width / res.naturalWidth, canvas.height / res.naturalHeight);
    const w = res.naturalWidth * k, h = res.naturalHeight * k;
    const x0 = (canvas.width - w) / 2, y0 = (canvas.height - h) / 2;
    ctx.drawImage(res, x0, y0, w, h);
    const org = imgs.original;
    const sx = x0 + w * split;
    if (org) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0, y0, w * split, h);
      ctx.clip();
      ctx.drawImage(org, x0, y0, w, h);
      ctx.restore();
      ctx.fillStyle = "#fff";
      ctx.fillRect(sx - dpr, y0, 2 * dpr, h);
      ctx.font = `600 ${11 * dpr}px sans-serif`;
      ctx.textBaseline = "top";
      const tag = (s, x, align) => {
        ctx.textAlign = align;
        ctx.fillStyle = "rgba(0,0,0,0.55)";
        const tw = ctx.measureText(s).width + 10 * dpr;
        ctx.fillRect(align === "left" ? x : x - tw, y0 + 6 * dpr, tw, 18 * dpr);
        ctx.fillStyle = "#fff";
        ctx.fillText(s, align === "left" ? x + 5 * dpr : x - 5 * dpr, y0 + 9 * dpr);
      };
      tag("before", x0 + 6 * dpr, "left");
      tag("after", x0 + w - 6 * dpr, "right");
    }
    for (const [i, f] of (info?.faces ?? []).entries()) {
      const [a, b, c, d] = f.box;
      ctx.strokeStyle = faceColor(f.s);
      ctx.lineWidth = 2 * dpr;
      ctx.strokeRect(x0 + a * w, y0 + b * h, (c - a) * w, (d - b) * h);
      ctx.fillStyle = faceColor(f.s);
      ctx.font = `600 ${11 * dpr}px sans-serif`;
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(`${i + 1}${f.s != null ? " " + f.s.toFixed(2) : ""}`, x0 + a * w, y0 + b * h - 2 * dpr);
    }
  }

  function load(which, ref) {
    const u = viewUrl(ref);
    if (!u) { imgs[which] = null; draw(); return; }
    const im = new Image();
    im.onload = () => { if (info && viewUrl(info[which]) === u) { imgs[which] = im; draw(); } };
    im.src = u;
  }

  function render() {
    const [bg, msg] = STATES[state];
    banner.style.background = bg;
    banner.textContent = msg;
    const fs = info?.faces ?? [];
    faces.innerHTML = "";
    if (fs.length) {
      const label = document.createElement("span");
      label.textContent = "Faces: ";
      faces.append(label);
      fs.forEach((f, i) => {
        const s = document.createElement("span");
        s.style.color = faceColor(f.s);
        s.style.marginRight = "10px";
        s.textContent = `${i + 1} ${f.s != null ? f.s.toFixed(2) : f.note}`;
        faces.append(s);
      });
    } else if (info?.original || isVideo) {
      faces.textContent = (info?.report ?? [])[1] ?? "";
    }
    text.style.display = info?.text ? "block" : "none";
    if (info?.text && text.value !== info.text) text.value = info.text;
    const canApprove = !!info && state === "waiting";
    approveBtn.disabled = !canApprove;
    approveBtn.style.opacity = canApprove ? "1" : "0.45";
    retryBtn.disabled = !info;
    retryBtn.style.opacity = info ? "1" : "0.45";
    ovLine.style.display = override ? "block" : "none";
    ovName.textContent = override ? `Loaded image: ${override.split("/").pop()}` : "";
    draw();
  }

  approveBtn.addEventListener("click", async (e) => {
    e.stopPropagation();
    if (!info || state !== "waiting") return;
    approved = info.key;
    state = "running";
    note.textContent = "";
    render();
    app.graph.setDirtyCanvas(true, true);
    try { await queue(); } catch (err) { note.textContent = `couldn't queue: ${err}`; }
  });
  retryBtn.addEventListener("click", async (e) => {
    e.stopPropagation();
    const found = seededUpstream(node);
    if (!found) { note.textContent = "No seeded node upstream: change the seed or prompt yourself and run."; return; }
    const v = Math.floor(Math.random() * 2 ** 48);
    override = "";                                    // a new take replaces any loaded image
    found.widget.value = v;
    found.widget.callback?.(v);
    note.textContent = `New seed ${v} on "${found.node.title || found.node.type}".`;
    state = "running";
    render();
    app.graph.setDirtyCanvas(true, true);
    try { await queue(); } catch (err) { note.textContent = `couldn't queue: ${err}`; }
  });

  loadBtn.addEventListener("click", (e) => { e.stopPropagation(); picker.click(); });
  picker.addEventListener("change", async () => {
    const file = picker.files?.[0];
    picker.value = "";
    if (!file) return;
    note.textContent = `Uploading ${file.name}…`;
    try {
      const body = new FormData();
      body.append("image", file);
      body.append("type", "input");
      body.append("subfolder", "photofinish_qa");
      const resp = await api.fetchApi("/upload/image", { method: "POST", body });
      if (resp.status !== 200) throw new Error(`upload failed (${resp.status})`);
      const f = await resp.json();
      override = f.subfolder ? `${f.subfolder}/${f.name}` : f.name;
      state = "running";
      note.textContent = `Using ${f.name}; running the rest of the workflow.`;
      render();
      app.graph.setDirtyCanvas(true, true);
      await queue();
    } catch (err) {
      note.textContent = `Couldn't load the image: ${err.message ?? err}`;
    }
  });
  ovClear.addEventListener("click", (e) => {
    e.stopPropagation();
    override = "";
    if (state === "override") state = info ? "waiting" : "idle";
    note.textContent = "Cleared. The next run checks the image that comes in.";
    render();
    app.graph.setDirtyCanvas(true, true);
  });

  let dragging = false;
  const setSplit = (e) => {
    const r = canvas.getBoundingClientRect();
    const res = imgs.result;
    if (!res) return;
    const k = Math.min(r.width / res.naturalWidth, r.height / res.naturalHeight);
    const w = res.naturalWidth * k;
    split = Math.min(1, Math.max(0, (e.clientX - r.left - (r.width - w) / 2) / w));
    draw();
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!imgs.original) return;
    e.stopPropagation();
    dragging = true;
    canvas.setPointerCapture(e.pointerId);
    setSplit(e);
  });
  canvas.addEventListener("pointermove", (e) => { if (dragging) setSplit(e); });
  const end = () => { dragging = false; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("mousedown", (e) => { if (imgs.original) e.stopPropagation(); });
  canvas.addEventListener("dblclick", (e) => {
    e.stopPropagation();
    const u = viewUrl(info?.result);
    if (u) window.open(u, "_blank");
  });

  function apply(q) {
    const media = (x) => (x?.video ?? x?.result)?.filename;
    const changed = !info || media(info) !== media(q);
    info = q;
    state = q.state;
    note.textContent = "";
    if (changed && isVideo) {
      player.src = viewUrl(q.video) ?? "";
    } else if (changed) {
      imgs = { result: null, original: null };
      load("result", q.result);
      load("original", q.original);
    }
    render();
  }
  const onExecuted = (e) => {
    const d = e.detail;
    if (String(d?.display_node ?? d?.node) !== String(node.id)) return;
    const q = d.output?.qa?.[0];
    if (q) apply(q);
  };
  api.addEventListener("executed", onExecuted);
  // after a page reload or a workflow-tab switch the panel starts empty: pick up the last result
  // the frontend still holds for this node
  const restore = setInterval(() => {
    if (!node.graph && !root.isConnected) { clearInterval(restore); return; }
    if (info) return;
    const q = app.nodeOutputs?.[String(node.id)]?.qa?.[0];
    if (q) apply(q);
  }, 1000);
  new ResizeObserver(draw).observe(viewer);
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    api.removeEventListener("executed", onExecuted);
    clearInterval(restore);
    return onRemoved?.apply(this, arguments);
  };

  const widget = node.addDOMWidget(inputName, "PHOTOFINISH_QA", root, {
    getValue: () => (override ? JSON.stringify({ approved, override }) : approved),
    setValue: (v) => {
      approved = typeof v === "string" ? v : "";
      override = "";
      if (approved.startsWith("{")) {
        try { const o = JSON.parse(approved); approved = o.approved ?? ""; override = o.override ?? ""; } catch { approved = ""; }
      }
      render();
    },
    getMinHeight: () => 420,
    hideOnZoom: false,
  });
  render();
  return widget;
}

app.registerExtension({
  name: "PhotoFinish.QAGate",
  getCustomWidgets() {
    return {
      PHOTOFINISH_QA(node, inputName) {
        return { widget: createPanel(node, inputName) };
      },
    };
  },
  nodeCreated(node) {
    if (![NODE, VIDEO_NODE].includes(node.constructor?.comfyClass)) return;
    const [w, h] = node.size;
    node.setSize([Math.max(w, 420), Math.max(h, 640)]);
  },
});
