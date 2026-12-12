import { FilesetResolver, HandLandmarker } from "./vision_bundle.js?v=8";
import { classify } from "./classify.js?v=8";

const els = {
  video: document.getElementById("cam"),
  canvas: document.getElementById("overlay"),
  dot: document.getElementById("dot"),
  status: document.getElementById("status"),
  card: document.getElementById("lettercard"),
  letter: document.getElementById("letter"),
  meter: document.getElementById("meter"),
  text: document.getElementById("text"),
  space: document.getElementById("space"),
  back: document.getElementById("back"),
  clear: document.getElementById("clear"),
  tap: document.getElementById("tapstart"),
  barfill: document.getElementById("barfill"),
  hint: document.getElementById("hint"),
  infobtn: document.getElementById("infobtn"),
  sheet: document.getElementById("sheet"),
  closeinfo: document.getElementById("closeinfo"),
};

const ctx = els.canvas.getContext("2d");

// A letter must hold this long, at this confidence, before it is written.
const DWELL_MS = 720;
const MIN_SCORE = 0.6;
const MIN_MARGIN = 0.1;
const RELEASE_MS = 260;
const DETECT_INTERVAL_MS = 45;

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const state = {
  text: "",
  running: false,
  modelReady: false,
  lastVideoTime: -1,
  lastDetect: 0,
  candidate: null,
  candidateSince: 0,
  gate: null,
  gateClearedAt: 0,
  camLabel: "",
  handSeen: false,
  rafId: 0,
};

let vision = null;
let landmarker = null;
let stream = null;

function setStatus(label, kind) {
  els.status.textContent = label;
  els.dot.className = "dot" + (kind ? " " + kind : "");
}

/* ---------- model ---------- */

// Sizes are known, so the bar can show real megabytes instead of a spinner.
const SIZES = { simd: 9423986, nosimd: 9294247, model: 7819105 };
const MB = (n) => (n / 1048576).toFixed(1);

function progress(done, total, label) {
  const frac = total ? Math.min(1, done / total) : 0;
  els.barfill.style.width = Math.round(frac * 100) + "%";
  setStatus(label + " · " + MB(done) + " of " + MB(total) + " MB", "warn");
}

async function download(url, expected, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(label + " " + res.status);
  const total = expected || Number(res.headers.get("content-length")) || 0;
  if (!res.body || !res.body.getReader) {
    const buf = new Uint8Array(await res.arrayBuffer());
    progress(buf.length, total || buf.length, label);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    progress(received, total, label);
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

// The model is the expensive part of a first visit, so keep the bytes on the
// device. A repeat visit then costs nothing for the model, even after the
// browser's http cache has expired.
const IDB_NAME = "sign-model";
const IDB_STORE = "files";
const MODEL_KEY = "hand_landmarker.v1";

function idbOpen() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(IDB_STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function savedModel() {
  try {
    const db = await idbOpen();
    const buf = await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(MODEL_KEY);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
    if (buf && buf.byteLength === SIZES.model) return new Uint8Array(buf);
    return null;
  } catch (err) {
    return null;
  }
}

async function saveModel(bytes) {
  try {
    const db = await idbOpen();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(bytes, MODEL_KEY);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch (err) {
    // private mode, quota, anything: the http cache still covers us
  }
}

function withTimeout(promise, ms, label) {
  let t;
  const guard = new Promise((_, reject) => {
    t = setTimeout(() => reject(new Error(label)), ms);
  });
  return Promise.race([promise, guard]).finally(() => clearTimeout(t));
}

async function loadModel() {
  if (state.modelReady) return;
  setStatus("starting up…", "warn");
  vision = await FilesetResolver.forVisionTasks(".");

  // Fetch the engine and the model here, so the bar has something to show and
  // the loader later reads them from the cache instead of the network.
  const simd = await FilesetResolver.isSimdSupported();
  const wasmName = simd ? "vision_wasm_internal.wasm" : "vision_wasm_nosimd_internal.wasm";
  await download("./" + wasmName, simd ? SIZES.simd : SIZES.nosimd, "engine");
  let modelBuffer = await savedModel();
  if (modelBuffer) {
    els.barfill.style.width = "100%";
    setStatus("hand model · saved on this device", "warn");
  } else {
    modelBuffer = await download("./hand_landmarker.task", SIZES.model, "hand model");
    saveModel(modelBuffer);
  }

  els.barfill.style.width = "100%";
  setStatus("starting the tracker… (first time can take a minute)", "warn");

  // CPU keeps the hand model running everywhere; the GPU path can hang on
  // browsers without a usable GPU, so it is not used at all.
  const opts = {
    baseOptions: { modelAssetBuffer: modelBuffer, delegate: "CPU" },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  // Compiling the engine is the slow step on a cold visit: allow for it, but
  // never hang forever behind one word.
  landmarker = await withTimeout(
    HandLandmarker.createFromOptions(vision, opts),
    150000,
    "tracker timed out"
  );
  state.modelReady = true;
  els.barfill.style.width = "0%";
}

/* ---------- camera ---------- */

async function openCamera() {
  const constraints = {
    audio: false,
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    },
  };
  const s = await navigator.mediaDevices.getUserMedia(constraints);
  stream = s;
  els.video.srcObject = s;
  await els.video.play().catch(() => {});
  els.tap.hidden = true;
  state.running = true;
  setStatus("camera on", "live");
  if (!state.rafId) loop();
}

function cameraError(err) {
  const name = (err && err.name) || "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    // either a real block, or a browser that wants a tap first
    if (!state.tapped) {
      els.tap.hidden = false;
      state.camLabel = "waiting for a tap";
      setStatus("waiting for a tap", "warn");
      return;
    }
    state.camLabel = "camera blocked";
    setStatus("camera blocked", "warn");
    els.tap.hidden = true;
    return;
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    state.camLabel = "no camera here";
    setStatus("no camera here", "warn");
    els.tap.hidden = true;
    return;
  }
  state.camLabel = "camera unavailable";
  setStatus("camera unavailable", "warn");
}

async function boot() {
  try {
    await openCamera();
  } catch (err) {
    cameraError(err);
  }
  try {
    await loadModel();
  } catch (err) {
    els.barfill.style.width = "0%";
    setStatus("couldn't load the tracker · tap to retry", "warn");
    state.failed = true;
    return;
  }
  if (state.running) setStatus("camera on", "live");
  else setStatus(state.camLabel || "camera off", "warn");
}

document.addEventListener("click", (e) => {
  if (state.failed && !e.target.closest("button")) {
    state.failed = false;
    setStatus("retrying…", "warn");
    boot();
  }
});

els.tap.addEventListener("click", async () => {
  state.tapped = true;
  els.tap.hidden = true;
  setStatus("opening camera…");
  try {
    await openCamera();
  } catch (err) {
    cameraError(err);
  }
});

/* ---------- frame loop ---------- */

function loop() {
  state.rafId = requestAnimationFrame(loop);
  const v = els.video;
  if (!state.running || !state.modelReady) return;
  if (v.readyState < 2 || !v.videoWidth) return;
  const now = performance.now();
  if (now - state.lastDetect < DETECT_INTERVAL_MS) return;
  if (v.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = v.currentTime;
  state.lastDetect = now;

  let result = null;
  try {
    result = landmarker.detectForVideo(v, now);
  } catch (err) {
    return;
  }
  handle(result, v.videoWidth, v.videoHeight, now);
}

function handle(result, w, h, now) {
  const lm = result && result.landmarks && result.landmarks[0];
  if (!lm) {
    clearOverlay();
    els.card.classList.remove("on");
    if (state.candidate) {
      state.candidate = null;
      els.meter.style.width = "0%";
    }
    if (state.gate && now - state.gateClearedAt > RELEASE_MS) state.gate = null;
    state.gateClearedAt = now;
    if (state.running) setStatus("no hand in frame", "live");
    return;
  }

  draw(lm, w, h);
  if (!state.handSeen) {
    state.handSeen = true;
    els.hint.classList.add("gone");
  }

  const res = classify(lm, w, h);
  const ok = res.score >= MIN_SCORE && res.margin >= MIN_MARGIN;

  if (!ok) {
    els.card.classList.add("on", "low");
    els.letter.textContent = res.label;
    els.meter.style.width = "0%";
    if (state.gate && res.letter !== state.gate) state.gate = null;
    state.candidate = null;
    setStatus("reading…", "live");
    return;
  }

  els.card.classList.add("on");
  els.card.classList.remove("low");
  els.letter.textContent = res.label;

  if (state.gate === res.letter) {
    // same letter as the one just written: wait for the hand to change
    els.meter.style.width = "0%";
    state.candidate = null;
    setStatus("change letter", "live");
    return;
  }

  if (!state.candidate || state.candidate !== res.letter) {
    state.candidate = res.letter;
    state.candidateSince = now;
  }
  const held = now - state.candidateSince;
  els.meter.style.width = Math.min(100, (held / DWELL_MS) * 100) + "%";

  if (held >= DWELL_MS) {
    commit(res);
    state.gate = res.letter;
    state.candidate = null;
    els.meter.style.width = "0%";
  } else {
    setStatus("hold still…", "live");
  }
}

function commit(res) {
  const out = res.symbol || res.letter;
  if (out.length > 1) {
    // a word rather than a letter: keep it clear of the letters around it
    const head = state.text.replace(/\s+$/, "");
    state.text = (head ? head + " " : "") + out + " ";
  } else {
    state.text += out;
  }
  render();
  if (navigator.vibrate) navigator.vibrate(12);
}

/* ---------- drawing ---------- */

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = els.canvas.clientWidth || window.innerWidth;
  const h = els.canvas.clientHeight || window.innerHeight;
  els.canvas.width = Math.round(w * dpr);
  els.canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function mapper(w, h) {
  const cw = els.canvas.clientWidth || window.innerWidth;
  const ch = els.canvas.clientHeight || window.innerHeight;
  const scale = Math.max(cw / w, ch / h); // object-fit: cover
  const dw = w * scale;
  const dh = h * scale;
  const ox = (cw - dw) / 2;
  const oy = (ch - dh) / 2;
  return (p) => [ox + p.x * dw, oy + p.y * dh];
}

function draw(lm, w, h) {
  const map = mapper(w, h);
  const pts = lm.map(map);
  ctx.clearRect(0, 0, els.canvas.clientWidth, els.canvas.clientHeight);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "rgba(255,180,84,0.85)";
  ctx.beginPath();
  for (const [a, b] of CONNECTIONS) {
    ctx.moveTo(pts[a][0], pts[a][1]);
    ctx.lineTo(pts[b][0], pts[b][1]);
  }
  ctx.stroke();
  for (let i = 0; i < pts.length; i++) {
    const tip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
    ctx.beginPath();
    ctx.arc(pts[i][0], pts[i][1], tip ? 4.5 : 3, 0, Math.PI * 2);
    ctx.fillStyle = tip ? "#ffd7a1" : "rgba(255,255,255,0.92)";
    ctx.fill();
  }
}

function clearOverlay() {
  ctx.clearRect(0, 0, els.canvas.clientWidth, els.canvas.clientHeight);
}

/* ---------- text ---------- */

function render() {
  const t = state.text.slice(-160);
  const body = document.createElement("span");
  body.className = "body" + (t ? "" : " ghost");
  body.textContent = t || "fingerspell at the camera";
  const caret = document.createElement("span");
  caret.className = "caret";
  if (t) body.appendChild(caret);
  els.text.replaceChildren(body);
}

els.space.addEventListener("click", () => {
  if (!state.text || state.text.endsWith(" ")) return;
  state.text += " ";
  render();
});
els.back.addEventListener("click", () => {
  state.text = state.text.slice(0, -1);
  render();
});
els.clear.addEventListener("click", () => {
  state.text = "";
  state.gate = null;
  state.candidate = null;
  render();
});

/* ---------- about ---------- */
els.infobtn.addEventListener("click", () => (els.sheet.hidden = false));
els.closeinfo.addEventListener("click", () => (els.sheet.hidden = true));
els.sheet.addEventListener("click", (e) => {
  if (e.target === els.sheet) els.sheet.hidden = true;
});

/* ---------- start ---------- */
resizeCanvas();
window.addEventListener("resize", resizeCanvas);
window.addEventListener("orientationchange", () => setTimeout(resizeCanvas, 250));
render();
boot();

/* ---------- test harness (not used by the page itself) ---------- */
let imageLandmarker = null;
window.__signDebug = {
  ready: () => state.modelReady && state.running,
  classify: (lm, w, h) => classify(lm, w, h),
  async detectImage(url) {
    if (!imageLandmarker) {
      imageLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: "./hand_landmarker.task", delegate: "CPU" },
        runningMode: "IMAGE",
        numHands: 1,
      });
    }
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = url;
    await img.decode();
    const r = imageLandmarker.detect(img);
    if (!r.landmarks || !r.landmarks[0]) return { found: false };
    const res = classify(r.landmarks[0], img.naturalWidth, img.naturalHeight);
    return {
      found: true,
      letter: res.letter,
      score: +res.score.toFixed(3),
      margin: +res.margin.toFixed(3),
      runnerUp: res.runnerUp,
      features: {
        ext: res.features.ext,
        thumbOut: +res.features.thumb.out.toFixed(2),
        thumbToIndexTip: +res.features.thumb.toIndexTip.toFixed(2),
        thumbToMiddleTip: +res.features.thumb.toMiddleTip.toFixed(2),
        thumbToPinkyMcp: +res.features.thumb.toPinkyMcp.toFixed(2),
        spreadIm: +res.features.spread.im.toFixed(2),
        idxUp: +res.features.idxUp.toFixed(2),
        pointingDown: res.features.pointingDown,
      },
      top: Object.entries(res.scores).sort((a, b) => b[1] - a[1]).slice(0, 4)
        .map(([k, v]) => [k, +v.toFixed(2)]),
    };
  },
  // drive the live UI from a still image, for screenshots where no camera exists
  async feedImage(url) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = url;
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const g = c.getContext("2d");
    g.drawImage(img, 0, 0);
    setInterval(() => g.drawImage(img, 0, 0), 100);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    const s = c.captureStream(10);
    stream = s;
    els.video.srcObject = s;
    await els.video.play().catch(() => {});
    els.tap.hidden = true;
    state.running = true;
    setStatus("camera on", "live");
    if (!state.rafId) loop();
    return { ok: true, w: c.width, h: c.height };
  },
};
