// ASL fingerspelling classifier from 21 MediaPipe hand landmarks.
// Pure geometry: no training data, no server. Returns a letter plus a
// confidence score and the margin over the runner-up.
//
// Landmarks (MediaPipe Hands):
//  0 wrist
//  1..4  thumb  CMC, MCP, IP, TIP
//  5..8  index  MCP, PIP, DIP, TIP
//  9..12 middle
// 13..16 ring
// 17..20 pinky

export const KNOWN_LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"; // no J or Z: both need motion

// Shapes that write words instead of a letter. Each one is a handshape no
// letter uses, so they cannot be confused with the alphabet.
export const GESTURES = {
  ILY: { label: "\u2665", symbol: "I love you \u2665" },
  OPEN: { label: "\uD83D\uDC4B", symbol: "\uD83D\uDC4B" },
};

const FINGER_IDX = { index: 5, middle: 9, ring: 13, pinky: 17 };

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (v) => Math.hypot(v[0], v[1], v[2]);
const dist = (a, b) => len(sub(a, b));

function angleDeg(a, b, c) {
  const u = sub(a, b);
  const v = sub(c, b);
  const d = len(u) * len(v);
  if (d < 1e-9) return 0;
  let x = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / d;
  x = x < -1 ? -1 : x > 1 ? 1 : x;
  return (Math.acos(x) * 180) / Math.PI;
}

// 1 when v == target, falling to 0 at |v-target| == tol.
const near = (v, target, tol) => clamp01(1 - Math.abs(v - target) / tol);
const above = (v, t, span) => clamp01((v - t) / span);
const below = (v, t, span) => clamp01((t - v) / span);
const and = (...xs) => Math.min(...xs);

function toPoints(lms, w, h) {
  return lms.map((p) => [p.x * w, p.y * h, (p.z || 0) * w]);
}

export function features(landmarks, w, h) {
  const P = toPoints(landmarks, w, h);
  const wrist = P[0];
  const midMcp = P[9];
  const idxMcp = P[5];
  const pinkyMcp = P[17];

  const palmLen = dist(wrist, midMcp) || 1e-6;
  const palmWid = dist(idxMcp, pinkyMcp) || 1e-6;
  const unit = (palmLen + palmWid) / 2 || 1e-6;

  const palmCenter = [0, 1, 2].map(
    (k) => (P[0][k] + P[5][k] + P[9][k] + P[13][k] + P[17][k]) / 5
  );

  const ext = {};
  const curl = {};
  const angPip = {};
  const ratio = {};
  for (const [name, base] of Object.entries(FINGER_IDX)) {
    const mcp = P[base];
    const pip = P[base + 1];
    const dip = P[base + 2];
    const tip = P[base + 3];
    const r = dist(tip, wrist) / (dist(mcp, wrist) || 1e-6);
    const aPip = angleDeg(mcp, pip, tip);
    const aDip = angleDeg(pip, dip, tip);
    // extended fingers reach well past their own knuckle and stay straight
    const e = clamp01((r - 1.02) / 0.5) * 0.6 + clamp01((aPip - 95) / 65) * 0.4;
    ext[name] = clamp01(e);
    curl[name] = 1 - ext[name];
    angPip[name] = aPip;
    ratio[name] = r;
    void aDip;
  }

  const tTip = P[4];
  const thumb = {
    out: dist(tTip, palmCenter) / unit,
    toIndexTip: dist(tTip, P[8]) / unit,
    toMiddleTip: dist(tTip, P[12]) / unit,
    toPinkyMcp: dist(tTip, P[17]) / unit,
    toIndexMcp: dist(tTip, P[5]) / unit,
    straight: angleDeg(P[1], P[3], P[4]),
    ext: clamp01((dist(tTip, palmCenter) / unit - 0.7) / 0.45),
  };

  const spread = {
    im: dist(P[8], P[12]) / unit,
    mr: dist(P[12], P[16]) / unit,
    imMcp: dist(P[5], P[9]) / unit,
  };

  // where the hand points: wrist -> middle knuckle
  const upVec = sub(midMcp, wrist);
  const upY = upVec[1] / (len(upVec) || 1e-6); // +1 = knuckles below wrist (pointing down)
  const upX = upVec[0] / (len(upVec) || 1e-6);
  const pointingDown = upY > 0.45;
  const pointingSide = Math.abs(upX) > 0.6 && Math.abs(upY) < 0.5;

  const idxDir = sub(P[8], P[5]);
  const idxLen = len(idxDir) || 1e-6;
  const idxUp = -idxDir[1] / idxLen; // +1 = index points up the screen
  const idxSide = Math.abs(idxDir[0]) / idxLen;

  return {
    P,
    unit,
    palmLen,
    palmWid,
    ext,
    curl,
    angPip,
    ratio,
    thumb,
    spread,
    pointingDown,
    pointingSide,
    idxUp,
    idxSide,
    wrist,
    tips: { index: P[8], middle: P[12], ring: P[16], pinky: P[20] },
  };
}

// Each letter returns a 0..1 score built from soft ANDs of its defining
// features. Scores are compared; a letter only counts when it wins clearly.
function scoreLetter(f) {
  const { ext, curl, thumb, spread, angPip, ratio } = f;
  const fourUp = (v) => and(above(ext.index, v, 0.3), above(ext.middle, v, 0.3), above(ext.ring, v, 0.3), above(ext.pinky, v, 0.3));
  // curl runs 1 (folded) to 0 (straight), so "down" means a HIGH curl.
  const fourDown = (v) => and(above(curl.index, v + 0.3, 0.3), above(curl.middle, v + 0.3, 0.3), above(curl.ring, v + 0.3, 0.3), above(curl.pinky, v + 0.3, 0.3));
  const othersDown = (...names) => Math.min(...names.map((n) => above(curl[n], 0.55, 0.3)));
  const tipsCloseToThumb = Math.max(
    thumb.toIndexTip,
    thumb.toMiddleTip,
    dist(f.tips.ring, f.P[4]) / f.unit,
    dist(f.tips.pinky, f.P[4]) / f.unit
  );

  const s = {};

  // A: fist, thumb up alongside the index, pointing away from the palm
  s.A = and(
    fourDown(0.35),
    above(thumb.out, 0.95, 0.35),
    above(thumb.toPinkyMcp, 0.9, 0.4),
    above(thumb.straight, 130, 60)
  );

  // B: four fingers up together, thumb folded across the palm
  s.B = and(fourUp(0.62), below(thumb.out, 1.0, 0.35));

  // C: everything half curled into a C, thumb open but not touching
  s.C = and(
    above(ext.index, 0.12, 0.3),
    below(ext.index, 0.62, 0.3),
    above(ext.middle, 0.12, 0.3),
    below(ext.middle, 0.62, 0.3),
    above(ext.ring, 0.1, 0.3),
    below(ext.ring, 0.62, 0.3),
    above(ext.pinky, 0.1, 0.3),
    below(ext.pinky, 0.65, 0.3),
    above(thumb.out, 0.9, 0.4),
    above(thumb.toIndexTip, 0.4, 0.25),
    below(thumb.toIndexTip, 1.1, 0.3)
  );

  // D: index up, thumb meets the middle finger, other three folded
  s.D = and(
    above(ext.index, 0.6, 0.3),
    othersDown("middle", "ring", "pinky"),
    below(thumb.toMiddleTip, 0.95, 0.45),
    below(thumb.out, 1.1, 0.4),
    above(thumb.out, 0.5, 0.4)
  );

  // E: fingertips folded onto the thumb, thumb tucked under them
  s.E = and(
    below(ext.index, 0.45, 0.3),
    below(ext.middle, 0.45, 0.3),
    below(ext.ring, 0.45, 0.3),
    below(ext.pinky, 0.5, 0.3),
    below(thumb.out, 0.95, 0.35),
    below(thumb.toIndexTip, 0.85, 0.4),
    above(angPip.index, 60, 40)
  );

  // F: thumb and index pinch, three fingers up
  s.F = and(
    below(thumb.toIndexTip, 0.5, 0.3),
    above(ext.middle, 0.55, 0.3),
    above(ext.ring, 0.55, 0.3),
    above(ext.pinky, 0.55, 0.3)
  );

  // G: index out to the side, thumb parallel, hand sideways
  s.G = and(
    above(ext.index, 0.5, 0.3),
    othersDown("middle", "ring", "pinky"),
    above(thumb.out, 1.0, 0.4),
    above(thumb.toIndexTip, 0.6, 0.4),
    f.pointingDown ? 0 : 1,
    below(Math.abs(f.idxUp), 0.55, 0.5)
  );

  // H: index and middle together sideways, thumb folded
  s.H = and(
    above(ext.index, 0.55, 0.3),
    above(ext.middle, 0.55, 0.3),
    othersDown("ring", "pinky"),
    below(spread.im, 0.55, 0.35),
    below(thumb.out, 1.0, 0.35),
    below(Math.abs(f.idxUp), 0.5, 0.5)
  );

  // I: pinky only
  s.I = and(above(ext.pinky, 0.6, 0.3), othersDown("index", "middle", "ring"), below(thumb.out, 1.05, 0.4));

  // K: index and middle up and apart, thumb up between them
  s.K = and(
    above(ext.index, 0.55, 0.3),
    above(ext.middle, 0.55, 0.3),
    othersDown("ring", "pinky"),
    above(spread.im, 0.55, 0.4),
    above(thumb.out, 1.0, 0.4),
    above(thumb.toMiddleTip, 0.5, 0.4),
    f.pointingDown ? 0 : 1
  );

  // L: index up, thumb straight out at a right angle
  s.L = and(
    above(ext.index, 0.7, 0.3),
    othersDown("middle", "ring", "pinky"),
    above(thumb.out, 1.1, 0.4),
    above(thumb.straight, 145, 50),
    above(thumb.toIndexTip, 0.75, 0.4)
  );

  // M: three fingers folded over the thumb
  s.M = and(
    below(ext.index, 0.4, 0.3),
    below(ext.middle, 0.4, 0.3),
    below(ext.ring, 0.45, 0.3),
    below(ext.pinky, 0.6, 0.35),
    below(thumb.out, 0.9, 0.35),
    below(thumb.toIndexTip, 0.7, 0.4)
  );

  // N: two fingers folded over the thumb
  s.N = and(
    below(ext.index, 0.4, 0.3),
    below(ext.middle, 0.4, 0.3),
    below(ext.ring, 0.45, 0.3),
    below(ext.pinky, 0.6, 0.35),
    below(thumb.toMiddleTip, 0.6, 0.35),
    above(thumb.toIndexTip, 0.35, 0.3)
  );

  // O: every fingertip meets the thumb
  s.O = and(below(tipsCloseToThumb, 0.62, 0.3), above(ext.middle, 0.15, 0.3), below(ext.middle, 0.75, 0.3));

  // P: K pointing down
  s.P = and(
    above(ext.index, 0.5, 0.3),
    above(ext.middle, 0.5, 0.3),
    othersDown("ring", "pinky"),
    above(spread.im, 0.5, 0.4),
    above(thumb.out, 0.95, 0.4),
    f.pointingDown ? 1 : 0
  );

  // Q: G pointing down
  s.Q = and(
    above(ext.index, 0.45, 0.3),
    othersDown("middle", "ring", "pinky"),
    above(thumb.out, 0.95, 0.4),
    f.pointingDown ? 1 : 0
  );

  // R: index and middle crossed
  s.R = and(
    above(ext.index, 0.5, 0.3),
    above(ext.middle, 0.5, 0.3),
    othersDown("ring", "pinky"),
    below(spread.im, 0.42, 0.3),
    above(spread.imMcp, 0.6, 0.4),
    below(thumb.out, 1.05, 0.4)
  );

  // S: fist with the thumb wrapped across the front
  s.S = and(
    fourDown(0.35),
    below(thumb.out, 1.0, 0.3),
    below(thumb.toPinkyMcp, 0.95, 0.35),
    below(thumb.straight, 165, 45)
  );

  // T: thumb tucked between index and middle
  s.T = and(
    below(ext.index, 0.55, 0.3),
    below(ext.middle, 0.45, 0.3),
    below(ext.ring, 0.5, 0.3),
    below(ext.pinky, 0.6, 0.35),
    below(thumb.toIndexMcp, 0.7, 0.35),
    below(thumb.out, 1.0, 0.4)
  );

  // U: index and middle up together
  s.U = and(
    above(ext.index, 0.6, 0.3),
    above(ext.middle, 0.6, 0.3),
    othersDown("ring", "pinky"),
    below(spread.im, 0.5, 0.3),
    above(f.idxUp, 0.35, 0.4),
    below(thumb.out, 1.05, 0.4)
  );

  // V: index and middle up and apart
  s.V = and(
    above(ext.index, 0.6, 0.3),
    above(ext.middle, 0.6, 0.3),
    othersDown("ring", "pinky"),
    above(spread.im, 0.85, 0.45),
    above(f.idxUp, 0.3, 0.4),
    below(thumb.out, 1.0, 0.4)
  );

  // W: three fingers up
  s.W = and(
    above(ext.index, 0.6, 0.3),
    above(ext.middle, 0.6, 0.3),
    above(ext.ring, 0.55, 0.3),
    below(ext.pinky, 0.6, 0.35),
    below(thumb.out, 1.0, 0.4)
  );

  // X: index hooked over, not straight
  s.X = and(
    above(ratio.index, 1.05, 0.35),
    below(ratio.index, 1.55, 0.35),
    below(angPip.index, 135, 45),
    above(angPip.index, 55, 35),
    othersDown("middle", "ring", "pinky"),
    below(thumb.out, 1.05, 0.4)
  );

  // Y: thumb and pinky out, three folded
  s.Y = and(
    above(ext.pinky, 0.6, 0.3),
    othersDown("index", "middle", "ring"),
    above(thumb.out, 1.0, 0.4),
    above(thumb.toPinkyMcp, 0.75, 0.4)
  );

  // I love you: thumb, index and pinky out; middle and ring folded.
  s.ILY = and(
    above(ext.index, 0.6, 0.3),
    above(ext.pinky, 0.6, 0.3),
    above(curl.middle, 0.6, 0.3),
    above(curl.ring, 0.6, 0.3),
    above(thumb.out, 0.95, 0.35)
  );

  // Open flat hand: every finger up and the thumb clear of the palm, which is
  // what separates it from B (same four fingers, thumb folded across).
  s.OPEN = and(
    above(ext.index, 0.6, 0.3),
    above(ext.middle, 0.6, 0.3),
    above(ext.ring, 0.6, 0.3),
    above(ext.pinky, 0.6, 0.3),
    above(thumb.out, 1.15, 0.35)
  );

  return s;
}

export function classify(landmarks, w, h) {
  const f = features(landmarks, w, h);
  const s = scoreLetter(f);
  const ranked = Object.entries(s).sort((a, b) => b[1] - a[1]);
  const [key, score] = ranked[0];
  const second = ranked[1] ? ranked[1][1] : 0;
  const gesture = GESTURES[key];
  return {
    letter: key,
    label: gesture ? gesture.label : key,
    symbol: gesture ? gesture.symbol : key,
    isGesture: !!gesture,
    score,
    margin: score - second,
    runnerUp: ranked[1] ? ranked[1][0] : null,
    scores: s,
    features: f,
  };
}
