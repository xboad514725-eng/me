import { FilesetResolver, HandLandmarker } from "./vision_bundle.js?v=3";
import { classify } from "./classify.js?v=3";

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

async function loadModel() {
  if (state.modelReady) return;
  setStatus("loading model…", "warn");
  vision = await FilesetResolver.forVisionTasks(".");
  // CPU keeps the hand model running everywhere; the GPU path can hang on
  // browsers without a usable GPU, so it is not used at all.
  const opts = {
    baseOptions: { modelAssetPath: "./hand_landmarker.task", delegate: "CPU" },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    landmarker = await HandLandmarker.createFromOptions(vision, opts);
  } catch (err) {
    landmarker = await HandLandmarker.createFromOptions(vision, opts);
  }
  state.modelReady = true;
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
    setStatus("model failed to load", "warn");
    return;
  }
  if (state.running) setStatus("camera on", "live");
  else setStatus(state.camLabel || "camera off", "warn");
}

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

  const res = classify(lm, w, h);
  const ok = res.score >= MIN_SCORE && res.margin >= MIN_MARGIN;

  if (!ok) {
    els.card.classList.add("on", "low");
    els.letter.textContent = res.letter;
    els.meter.style.width = "0%";
    if (state.gate && res.letter !== state.gate) state.gate = null;
    state.candidate = null;
    setStatus("reading…", "live");
    return;
  }

  els.card.classList.add("on");
  els.card.classList.remove("low");
  els.letter.textContent = res.letter;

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
    commit(res.letter);
    state.gate = res.letter;
    state.candidate = null;
    els.meter.style.width = "0%";
  } else {
    setStatus("hold still…", "live");
  }
}

function commit(letter) {
  state.text += letter;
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
