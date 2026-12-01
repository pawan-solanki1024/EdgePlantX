// EdgePlantX - browser version. Same steps as app/pipeline.py, but everything runs in this page (no server).
"use strict";
const DISPLAY = 320, MIN_LEAF_FRACTION = 0.05, NO_LEAF_CONF = 0.75, CAM_ALPHA = 0.45, SEG_ALPHA = 0.5;
const $ = id => document.getElementById(id);
let disease, severity, meta, rules, W1, b1, W2, idxToClass, bins;

// ------------------------------------------------------------------ resize (same maths as Pillow BILINEAR)
function coeffs(inSize, outSize) {
  const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs;
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.max(Math.floor(center - support + 0.5), 0);
    const xmax = Math.min(Math.floor(center + support + 0.5), inSize);
    const w = []; let sum = 0;
    for (let x = xmin; x < xmax; x++) { const t = Math.abs((x - center + 0.5) / fs); const v = t < 1 ? 1 - t : 0; w.push(v); sum += v; }
    out.push({ xmin, w: w.map(v => v / (sum || 1)) });
  }
  return out;
}
// data: Float32Array/Uint8 in HWC layout with c channels. Returns Float32Array HWC.
function resize(data, w, h, c, ow, oh, roundToByte) {
  const cx = coeffs(w, ow), cy = coeffs(h, oh);
  const tmp = new Float32Array(h * ow * c);
  for (let y = 0; y < h; y++) for (let x = 0; x < ow; x++) {
    const { xmin, w: ws } = cx[x];
    for (let k = 0; k < c; k++) {
      let s = 0; for (let i = 0; i < ws.length; i++) s += ws[i] * data[(y * w + xmin + i) * c + k];
      tmp[(y * ow + x) * c + k] = roundToByte ? Math.min(255, Math.max(0, Math.round(s))) : s;
    }
  }
  const out = new Float32Array(oh * ow * c);
  for (let y = 0; y < oh; y++) { const { xmin, w: ws } = cy[y];
    for (let x = 0; x < ow; x++) for (let k = 0; k < c; k++) {
      let s = 0; for (let i = 0; i < ws.length; i++) s += ws[i] * tmp[((xmin + i) * ow + x) * c + k];
      out[(y * ow + x) * c + k] = roundToByte ? Math.min(255, Math.max(0, Math.round(s))) : s;
    }
  }
  return out;
}

async function readPhoto(file) {
  const bmp = await createImageBitmap(file);                       // applies the phone's rotation
  const m = Math.min(1, 1024 / Math.max(bmp.width, bmp.height));    // keep the page light on big photos
  const w = Math.max(1, Math.round(bmp.width * m)), h = Math.max(1, Math.round(bmp.height * m));
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const cx = cv.getContext("2d", { willReadFrequently: true });
  cx.imageSmoothingQuality = "high"; cx.drawImage(bmp, 0, 0, w, h);
  const rgba = cx.getImageData(0, 0, w, h).data, rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
  return { rgb, w, h };
}
function prep(photo, size, mean, std) {
  const a = resize(photo.rgb, photo.w, photo.h, 3, size, size, true), out = new Float32Array(3 * size * size);
  for (let i = 0; i < size * size; i++) for (let k = 0; k < 3; k++) out[k * size * size + i] = (a[i * 3 + k] / 255 - mean[k]) / std[k];
  return new ort.Tensor("float32", out, [1, 3, size, size]);
}
const softmax = x => { let m = -Infinity; for (const v of x) m = Math.max(m, v); const e = Array.from(x, v => Math.exp(v - m)); const s = e.reduce((p, q) => p + q, 0); return e.map(v => v / s); };
function jet(x) { x = Math.min(1, Math.max(0, x)); const f = v => Math.min(1, Math.max(0, v));
  return [f(1.5 - Math.abs(4 * x - 3)), f(1.5 - Math.abs(4 * x - 2)), f(1.5 - Math.abs(4 * x - 1))].map(v => v * 255); }

// ------------------------------------------------------------------ Grad-CAM from the last feature map
function gradcam(feats, C, H, Wd, classIdx) {
  const HW = H * Wd, pooled = new Float32Array(C), hid = W1.length / C;     // hid = 1024
  for (let c = 0; c < C; c++) { let s = 0; for (let i = 0; i < HW; i++) s += feats[c * HW + i]; pooled[c] = s / HW; }
  const g = new Float32Array(hid);
  for (let j = 0; j < hid; j++) { let z = b1[j]; const row = j * C; for (let c = 0; c < C; c++) z += W1[row + c] * pooled[c];
    const dh = z < -3 ? 0 : z > 3 ? 1 : (2 * z + 3) / 6; g[j] = dh * W2[classIdx * hid + j]; }
  const w = new Float32Array(C);
  for (let j = 0; j < hid; j++) { const gj = g[j]; if (gj === 0) continue; const row = j * C; for (let c = 0; c < C; c++) w[c] += W1[row + c] * gj; }
  const cam = new Float32Array(HW);
  for (let c = 0; c < C; c++) for (let i = 0; i < HW; i++) cam[i] += w[c] * feats[c * HW + i];
  for (let i = 0; i < HW; i++) cam[i] = Math.max(cam[i], 0);
  const big = resize(cam, Wd, H, 1, DISPLAY, DISPLAY, false);
  let mn = Infinity, mx = -Infinity; for (const v of big) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const peak = mx - mn; return big.map(v => peak > 0 ? (v - mn) / peak : 0);
}

// ------------------------------------------------------------------ advice rules (port of recommendation_engine.py)
const LEVELS = ["Healthy/Trace", "Mild", "Moderate", "Severe"];
const norm = s => String(s).toLowerCase().replace(/[^a-z0-9]/g, "");
const pretty = c => String(c).replace(/___/g, " - ").replace(/_/g, " ").trim();
function matchClass(name) { const k = norm(name); for (const key of Object.keys(rules.classes)) if (norm(key) === k) return key; return null; }
function levelOf(level, pct) {
  if (level != null) { const l = String(level).toLowerCase(); if (l.startsWith("n/a")) return null;
    for (const n of LEVELS) if (n.toLowerCase() === l || l.startsWith(n.toLowerCase().split("/")[0])) return n; }
  if (pct == null) return null;
  return pct < 1 ? "Healthy/Trace" : pct < 10 ? "Mild" : pct < 30 ? "Moderate" : "Severe";
}
function recommend(cls, sevLevel, sevPct, conf, runnerUp) {
  const key = matchClass(cls), disclaimer = rules.disclaimer, srcs = r => r.sources.map(s => ({ id: s, ...rules.sources[s] }));
  const pack = (status, o) => ({ status, steps: [], organic: [], organicNote: "", sources: [], verifyNote: null, evidence: null, evidenceNote: null, headingSteps: "What to do", disclaimer, ...o });
  if (key == null) return pack("unknown", { headline: "No advice available for this class.", steps: ["Ask your local agriculture extension office."] });
  const rule = rules.classes[key];
  if (conf != null && conf < rules.confidence.uncertain_below) {
    const alt = runnerUp ? ` Second guess: ${pretty(runnerUp[0])} (${Math.round(runnerUp[1] * 100)}%).` : "";
    return pack("uncertain", { headline: `The model is not sure (${Math.round(conf * 100)}% confident).${alt}`,
      steps: ["Retake the photo: one leaf filling the frame, daylight, plain background, in focus.", "Do not spray anything based on this result.", "If the problem keeps spreading, ask a local plant-health expert."] });
  }
  const verify = (conf != null && conf < rules.confidence.verify_below) ? "Moderate confidence: confirm the diagnosis with a local expert before treating." : null;
  if (rule.kind === "healthy")
    return pack("healthy", { headline: (`No disease detected on this ${rule.plant.toLowerCase()} leaf. ` + (rule.caveat || "")).trim(), steps: [...rule.cultural], sources: srcs(rule), verifyNote: verify, headingSteps: "Keep it healthy" });
  const lvl = rule.severity_applicable ? levelOf(sevLevel, sevPct) : null;
  let steps = [], organic = [...rule.organic], sevText;
  if (lvl == null) {
    steps = [...rule.cultural];
    sevText = !rule.severity_applicable ? "Severity: not applicable for this problem (no distinct spots to measure)." : "Severity: could not be measured from this photo.";
    if (rule.aggressive) steps.unshift("Act promptly: this problem spreads and cannot be cured on an infected plant.");
  } else {
    sevText = `Severity: ${lvl}${sevPct != null ? ` (${Math.round(sevPct)}% of the leaf)` : ""}.`;
    if (lvl === "Healthy/Trace") { steps = ["Very little affected area detected. Watch closely and re-check in 5 to 7 days.", ...rule.cultural.slice(0, 3)]; organic = []; }
    else if (lvl === "Mild") steps = ["Act early: remove the few affected leaves and re-check in 5 to 7 days." + (rule.aggressive ? " This disease can spread fast in the right weather, so do not wait." : ""), ...rule.cultural];
    else if (lvl === "Moderate") steps = ["Act now to stop it spreading; re-check every 3 to 5 days.", ...rule.escalation.slice(1), ...rule.cultural];
    else { steps = ["Serious level: act today.", ...rule.escalation]; if (!rule.escalation.length) steps.push("Remove and safely dispose of the most affected leaves or plants; do not leave them in the field.");
      steps.push(...rule.cultural, "Ask a local plant-health expert for advice."); }
  }
  return pack("ok", { headline: `${rule.plant} - ${rule.disease}. ${sevText}`, steps, organic, organicNote: rule.organic_note, sources: srcs(rule), verifyNote: verify, severity: lvl, evidence: rule.evidence, evidenceNote: rule.evidence_note });
}

// ------------------------------------------------------------------ analysis
async function analyze(file) {
  const t0 = performance.now(), photo = await readPhoto(file);
  const base = resize(photo.rgb, photo.w, photo.h, 3, DISPLAY, DISPLAY, true);

  let t = performance.now();
  const dm = meta.disease, sm = meta.severity;
  const out = await disease.run({ input: prep(photo, dm.img_size, dm.mean, dm.std) });
  const logits = out[disease.outputNames[0]], feats = out[disease.outputNames[1]];
  const probs = softmax(logits.data), order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]);
  const top = order.slice(0, 3).map(i => ({ cls: idxToClass[i], prob: probs[i] }));
  const cls = top[0].cls, conf = top[0].prob, tDis = performance.now() - t;

  t = performance.now();
  const [, C, H, Wd] = feats.dims, cam = gradcam(feats.data, C, H, Wd, order[0]), tCam = performance.now() - t;
  const camImg = new Uint8ClampedArray(DISPLAY * DISPLAY * 4);
  for (let i = 0; i < DISPLAY * DISPLAY; i++) { const j = jet(cam[i]); for (let k = 0; k < 3; k++) camImg[i * 4 + k] = (1 - CAM_ALPHA) * base[i * 3 + k] + CAM_ALPHA * j[k]; camImg[i * 4 + 3] = 255; }

  t = performance.now();
  const S = sm.img_size, so = await severity.run({ input: prep(photo, S, sm.mean, sm.std) });
  const sd = so[severity.outputNames[0]].data, mask = new Uint8Array(S * S);
  for (let i = 0; i < S * S; i++) { let b = 0, bv = sd[i]; for (let k = 1; k < 3; k++) { const v = sd[k * S * S + i]; if (v > bv) { bv = v; b = k; } } mask[i] = b; }
  const tSev = performance.now() - t;
  let leafPx = 0, lesPx = 0; for (const m of mask) { if (m > 0) leafPx++; if (m === 2) lesPx++; }
  const leafFrac = leafPx / mask.length, pct = 100 * lesPx / Math.max(leafPx, 1);
  const segImg = new Uint8ClampedArray(DISPLAY * DISPLAY * 4), sc = S / DISPLAY;
  for (let y = 0; y < DISPLAY; y++) for (let x = 0; x < DISPLAY; x++) {
    const i = y * DISPLAY + x, m = mask[Math.floor((y + 0.5) * sc) * S + Math.floor((x + 0.5) * sc)];
    const col = m === 1 ? [60, 200, 60] : m === 2 ? [230, 40, 40] : null;
    for (let k = 0; k < 3; k++) segImg[i * 4 + k] = col ? (1 - SEG_ALPHA) * base[i * 3 + k] + SEG_ALPHA * col[k] : base[i * 3 + k]; segImg[i * 4 + 3] = 255;
  }

  const key = matchClass(cls), rule = key ? rules.classes[key] : null;
  const isHealthy = !!(rule && rule.kind === "healthy"), applicable = !!(rule && rule.severity_applicable), measured = leafFrac >= MIN_LEAF_FRACTION;
  let level = null; if (applicable && !isHealthy && measured) { for (const [up, name] of bins) if (pct < up) { level = name; break; } if (!level) level = bins[bins.length - 1][1]; }
  const runnerUp = top.length > 1 ? [top[1].cls, top[1].prob] : null;
  let status, advice;
  if (!measured && conf < NO_LEAF_CONF) {
    status = "no_leaf";
    advice = { headline: "No leaf found in the photo.", steps: ["Take a new photo with one leaf filling most of the frame, in daylight, on a plain background."], organic: [], organicNote: "", sources: [], disclaimer: rules.disclaimer, verifyNote: null };
  } else {
    advice = recommend(cls, level || "N/A", level ? pct : null, conf, runnerUp);
    if (!measured && applicable && !isHealthy) advice.verifyNote = ((advice.verifyNote || "") + " The leaf outline was not clearly found, so severity could not be measured; retake the photo on a plain, lighter background for a severity reading.").trim();
    status = advice.status;
  }
  return { status, cls, conf, top, base, camImg, segImg, advice, applicable: applicable && !isHealthy, measured, pct, level, leafFrac,
           ms: { disease: tDis, gradcam: tCam, severity: tSev, total: performance.now() - t0 } };
}

// ------------------------------------------------------------------ page
function el(tag, text, cls) { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }
function paint(id, rgbOrRgba, hasAlpha) {
  const cv = $(id), cx = cv.getContext("2d"), img = cx.createImageData(DISPLAY, DISPLAY);
  if (hasAlpha) img.data.set(rgbOrRgba); else for (let i = 0; i < DISPLAY * DISPLAY; i++) { for (let k = 0; k < 3; k++) img.data[i * 4 + k] = rgbOrRgba[i * 3 + k]; img.data[i * 4 + 3] = 255; }
  cx.putImageData(img, 0, 0);
}
function show(r) {
  $("result").hidden = false;
  $("r-name").textContent = pretty(r.cls);
  const pc = $("r-conf"); pc.textContent = `confidence ${Math.round(r.conf * 100)}%`; pc.className = "pill " + (r.conf >= 0.75 ? "ok" : r.conf >= 0.60 ? "warn" : "bad");
  const fl = $("r-flag"); fl.hidden = true;
  if (r.status === "uncertain") { fl.textContent = "not sure"; fl.hidden = false; fl.className = "pill bad"; }
  if (r.status === "no_leaf") { fl.textContent = "no leaf found"; fl.hidden = false; fl.className = "pill bad"; }
  if (r.status === "healthy") { fl.textContent = "healthy"; fl.hidden = false; fl.className = "pill ok"; }
  $("r-others").textContent = "Other possibilities: " + r.top.slice(1).map(t => `${pretty(t.cls)} (${Math.round(t.prob * 100)}%)`).join(", ");
  paint("c-orig", r.base, false); paint("c-cam", r.camImg, true); paint("c-seg", r.segImg, true);

  const sv = $("r-sev"); sv.replaceChildren();
  if (r.applicable && !r.measured) sv.append(el("div", "Could not be measured: the leaf outline was not clearly found in the photo (very dark leaf or busy background). Try a lighter, plain background."));
  else if (r.applicable && r.level) {
    const d = el("div"); d.append(el("strong", r.level), ` · ${r.pct.toFixed(1)}% of the leaf is affected`); sv.append(d);
    const bar = el("div", null, "bar"), sp = el("span"); sp.style.width = Math.min(r.pct, 100) + "%"; bar.append(sp); sv.append(bar);
    sv.append(el("small", "Measured from the leaf photo by the severity model (lesion area / leaf area). Levels: under 1% trace, under 10% mild, under 30% moderate, above severe."));
  } else if (r.status === "healthy") sv.append(el("div", "Not needed: the leaf looks healthy."));
  else sv.append(el("div", "Not applicable for this problem: it does not make distinct spots, so the affected area cannot be measured from the photo."));

  const a = r.advice, ad = $("r-adv"); ad.replaceChildren();
  $("r-adv-title").textContent = (r.status === "ok" || r.status === "healthy") ? "Advice" : "What to do now";
  const hl = el("p"); hl.style.margin = "0 0 6px"; hl.append(el("strong", a.headline)); ad.append(hl);
  if (a.verifyNote) ad.append(el("div", a.verifyNote, "warnbox"));
  if (a.steps.length) { const ol = el("ol"); a.steps.forEach(s => ol.append(el("li", s))); ad.append(ol); }
  if (a.organic.length) { const h = el("h2", "Organic options"); h.style.marginTop = "12px"; ad.append(h); const ul = el("ul"); a.organic.forEach(s => ul.append(el("li", s))); ad.append(ul); }
  else if (a.organicNote) { const p = el("p"); p.append(el("strong", "Organic options: "), a.organicNote); ad.append(p); }
  if (a.evidence === "limited" && a.evidenceNote) ad.append(el("p", "Note: " + a.evidenceNote, "muted"));
  if (a.sources.length) { const h = el("h2", "Sources"); h.style.marginTop = "12px"; ad.append(h); const tb = el("table");
    a.sources.forEach(s => { const tr = el("tr"), t1 = el("td", `[${s.id}]`), t2 = el("td"); t2.append(s.title, document.createElement("br"));
      const ln = el("a", s.url); ln.href = s.url; ln.target = "_blank"; ln.rel = "noopener"; const sm = el("small"); sm.append(ln); t2.append(sm); tr.append(t1, t2); tb.append(tr); }); ad.append(tb); }
  const f = el("p", a.disclaimer, "foot"); f.style.marginTop = "12px"; ad.append(f);
  const m = r.ms; $("r-time").textContent = `Processed on this device in ${Math.round(m.total)} ms (disease ${Math.round(m.disease)} ms, Grad-CAM ${Math.round(m.gradcam)} ms, severity ${Math.round(m.severity)} ms). No photo is stored or sent anywhere.`;
}
function fail(msg) { const e = $("error"); e.textContent = msg; e.hidden = false; }

async function init() {
  try {
    ort.env.wasm.wasmPaths = new URL("ort/", location.href).href; ort.env.wasm.numThreads = 1;
    const get = async (u, t) => { const r = await fetch(u); if (!r.ok) throw new Error("Could not load " + u); return t === "json" ? r.json() : r.arrayBuffer(); };
    const [m, ru, hb, dbuf, sbuf] = await Promise.all([get("models/edgeplantx_meta.json", "json"), get("treatment_rules.json", "json"), get("models/gradcam_head.bin"),
      get("models/disease_cam_fp32.onnx"), get("models/severity_fp32.onnx")]);
    meta = m; rules = ru;
    const all = new Float32Array(hb), C = 576, hid = 1024, nc = Object.keys(meta.disease.idx_to_class).length;
    W1 = all.subarray(0, hid * C); b1 = all.subarray(hid * C, hid * C + hid); W2 = all.subarray(hid * C + hid, hid * C + hid + nc * hid);
    idxToClass = {}; for (const [k, v] of Object.entries(meta.disease.idx_to_class)) idxToClass[+k] = v;
    bins = meta.severity.severity_bins.map(([u, n]) => [parseFloat(u), n]);
    const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    disease = await ort.InferenceSession.create(new Uint8Array(dbuf), opt); severity = await ort.InferenceSession.create(new Uint8Array(sbuf), opt);
    $("loading").hidden = true; $("f").hidden = false;
    if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost")) navigator.serviceWorker.register("sw.js").catch(() => {});
  } catch (e) { $("loading").hidden = true; fail("The models could not be loaded: " + e.message); }
}
let currentFile = null;
function setFile(file) {
  currentFile = file; $("error").hidden = true;
  const pv = $("preview"); if (pv.dataset.url) URL.revokeObjectURL(pv.dataset.url);
  pv.dataset.url = URL.createObjectURL(file); pv.src = pv.dataset.url; pv.style.display = "block";
  $("b").disabled = false;
}
async function run() {
  if (!currentFile) return;
  $("error").hidden = true; const b = $("b"); b.disabled = true; b.textContent = "Checking...";
  try { await new Promise(r => setTimeout(r, 30)); show(await analyze(currentFile)); $("result").scrollIntoView({ behavior: "smooth", block: "start" }); }
  catch (e) { fail("That file could not be read as a photo. Use a JPG or PNG image. (" + e.message + ")"); }
  b.disabled = false; b.textContent = "Check leaf";
}
$("f").addEventListener("submit", ev => { ev.preventDefault(); run(); });
$("file").addEventListener("change", () => { const f = $("file").files[0]; if (f) setFile(f); });
const drop = $("drop");
["dragenter", "dragover"].forEach(n => drop.addEventListener(n, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(n => drop.addEventListener(n, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f && f.type.startsWith("image/")) setFile(f); });
document.querySelectorAll("#samples button").forEach(btn => btn.addEventListener("click", async () => {
  try { const blob = await (await fetch(btn.dataset.src)).blob(); setFile(new File([blob], btn.dataset.src.split("/").pop(), { type: blob.type })); await run(); }
  catch (e) { fail("Could not load the sample image."); }
}));
init();
