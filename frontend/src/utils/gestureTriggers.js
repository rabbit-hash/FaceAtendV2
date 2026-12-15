/**
 * FaceAttend V2 — Client-Side Gesture Triggers & Sharpest-of-3 Capture
 * =====================================================================
 * Implements Proposal Kelompok 12 (Table I & Table III):
 *   - High-five (open palm, static hand) via MediaPipe Hands (21 landmarks)
 *   - Thumbs-up (static hand comparison trigger) via MediaPipe Hands
 *   - Smile (V1 comparison trigger) via MediaPipe FaceMesh
 *   - Unified parameters: confidence >= 0.8, 5 consecutive frames, 3 s cooldown
 *   - Landmark normalization by wrist position (0) and hand scale (0 -> 9) [21]
 *   - Sharpest of 3 frames selection via Laplacian variance on offscreen canvas
 */

export const CONSECUTIVE_FRAMES_REQUIRED = 5;
export const TRIGGER_CONFIDENCE_MIN = 0.8;
export const COOLDOWN_MS = 3000;

const MEDIAPIPE_HANDS_VERSION = '0.4.1646424915';
const MEDIAPIPE_FACE_MESH_VERSION = '0.4.1633559619';

const CDN_BASES = [
  'https://cdn.jsdelivr.net/npm',
  'https://unpkg.com',
];

/**
 * Create a hidden same-origin iframe so each MediaPipe legacy solution
 * (@mediapipe/hands and @mediapipe/face_mesh) gets its own isolated window.Module,
 * window.createMediapipeSolutionsWasm, and packed-assets globals — preventing the
 * classic Emscripten collision when switching between Hands and FaceMesh.
 */
function createIsolatedMediaPipeRealm(id) {
  const existing = document.getElementById(id);
  if (existing) existing.remove();

  const iframe = document.createElement('iframe');
  iframe.id = id;
  iframe.style.cssText =
    'position:fixed;width:0;height:0;border:0;opacity:0;pointer-events:none;left:-9999px;top:-9999px;';
  iframe.setAttribute('aria-hidden', 'true');
  document.body.appendChild(iframe);

  const doc = iframe.contentDocument;
  doc.open();
  doc.write('<!doctype html><html><head></head><body></body></html>');
  doc.close();
  return { iframe, win: iframe.contentWindow, doc };
}

function loadScriptInDoc(doc, src) {
  return new Promise((resolve, reject) => {
    const s = doc.createElement('script');
    s.src = src;
    s.crossOrigin = 'anonymous';
    s.onload = () => resolve();
    s.onerror = (e) => reject(new Error(`Failed to load ${src}`));
    doc.head.appendChild(s);
  });
}

async function loadMediaPipePackageInRealm(doc, pkgPath, entryFile) {
  let lastErr = null;
  for (const base of CDN_BASES) {
    const pkgBase = `${base}/${pkgPath}`;
    try {
      await loadScriptInDoc(doc, `${pkgBase}/${entryFile}`);
      return pkgBase;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error(`Could not load ${pkgPath}/${entryFile}`);
}

function wrapIsolatedDetector(instance, doc, maxWidth = 640) {
  const canvas = doc.createElement('canvas');
  const ctx = canvas.getContext('2d');
  let inFlight = false;

  return {
    onResults(cb) {
      instance.onResults(cb);
    },
    async send({ image }) {
      if (!image || inFlight) return;
      const vw = image.videoWidth || image.width || 640;
      const vh = image.videoHeight || image.height || 360;
      if (vw === 0 || vh === 0) return;

      const scale = Math.min(1, maxWidth / vw);
      const cw = Math.round(vw * scale);
      const ch = Math.round(vh * scale);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }

      inFlight = true;
      try {
        ctx.drawImage(image, 0, 0, cw, ch);
        await instance.send({ image: canvas });
      } finally {
        inFlight = false;
      }
    },
  };
}

let handsInstance = null;
let handsLoadingPromise = null;
export async function getMediaPipeHands() {
  if (handsInstance) return handsInstance;
  if (handsLoadingPromise) return handsLoadingPromise;

  handsLoadingPromise = (async () => {
    const { win, doc } = createIsolatedMediaPipeRealm('mp-hands-realm');
    const pkgBase = await loadMediaPipePackageInRealm(
      doc,
      `@mediapipe/hands@${MEDIAPIPE_HANDS_VERSION}`,
      'hands.js'
    );
    const hands = new win.Hands({
      locateFile: (f) => `${pkgBase}/${f}`,
    });
    hands.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: TRIGGER_CONFIDENCE_MIN,
      minTrackingConfidence: TRIGGER_CONFIDENCE_MIN,
    });
    if (typeof hands.initialize === 'function') {
      await hands.initialize();
    }
    handsInstance = wrapIsolatedDetector(hands, doc, 640);
    return handsInstance;
  })();

  try {
    return await handsLoadingPromise;
  } catch (err) {
    handsLoadingPromise = null;
    throw err;
  }
}

let faceMeshInstance = null;
let faceMeshLoadingPromise = null;
export async function getMediaPipeFaceMesh() {
  if (faceMeshInstance) return faceMeshInstance;
  if (faceMeshLoadingPromise) return faceMeshLoadingPromise;

  faceMeshLoadingPromise = (async () => {
    const { win, doc } = createIsolatedMediaPipeRealm('mp-facemesh-realm');
    const pkgBase = await loadMediaPipePackageInRealm(
      doc,
      `@mediapipe/face_mesh@${MEDIAPIPE_FACE_MESH_VERSION}`,
      'face_mesh.js'
    );
    const fm = new win.FaceMesh({
      locateFile: (f) => `${pkgBase}/${f}`,
    });
    fm.setOptions({
      maxNumFaces: 5,
      refineLandmarks: false,
      minDetectionConfidence: TRIGGER_CONFIDENCE_MIN,
      minTrackingConfidence: TRIGGER_CONFIDENCE_MIN,
    });
    if (typeof fm.initialize === 'function') {
      await fm.initialize();
    }
    faceMeshInstance = wrapIsolatedDetector(fm, doc, 640);
    return faceMeshInstance;
  })();

  try {
    return await faceMeshLoadingPromise;
  } catch (err) {
    faceMeshLoadingPromise = null;
    throw err;
  }
}

// ── Landmark Normalization [21] ─────────────────────────────
function dist2D(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

/**
 * Normalize 21 MediaPipe hand landmarks by translating wrist (0) to origin
 * and dividing by palm scale (wrist 0 -> middle MCP 9).
 */
export function normalizeHandLandmarks(landmarks) {
  if (!landmarks || landmarks.length < 21) return null;
  const wrist = landmarks[0];
  const midMcp = landmarks[9];
  const scale = dist2D(wrist, midMcp);
  if (scale < 1e-4) return null;

  return landmarks.map((pt) => ({
    x: (pt.x - wrist.x) / scale,
    y: (pt.y - wrist.y) / scale,
    z: ((pt.z || 0) - (wrist.z || 0)) / scale,
  }));
}

function normDistFromWrist(pt) {
  return Math.hypot(pt.x, pt.y);
}

/**
 * High-Five (Open Palm) rule from Proposal Section III:
 * After normalizing landmarks by wrist position and hand size, all five
 * fingertips (4, 8, 12, 16, 20) lie farther from the wrist than their
 * middle joints (3, 6, 10, 14, 18), with confidence >= 0.8.
 */
export function isHighFivePose(rawLandmarks, confidence = 1.0) {
  if (confidence < TRIGGER_CONFIDENCE_MIN) return false;
  const lm = normalizeHandLandmarks(rawLandmarks);
  if (!lm) return false;

  const fingerPairs = [
    [4, 3],   // Thumb tip vs IP
    [8, 6],   // Index tip vs PIP
    [12, 10], // Middle tip vs PIP
    [16, 14], // Ring tip vs PIP
    [20, 18], // Pinky tip vs PIP
  ];

  // Every fingertip must clearly extend farther from wrist than its middle joint
  const allExtended = fingerPairs.every(([tipIdx, midIdx]) => {
    const tipDist = normDistFromWrist(lm[tipIdx]);
    const midDist = normDistFromWrist(lm[midIdx]);
    return tipDist > midDist * 1.08;
  });
  if (!allExtended) return false;

  // Additional check: thumb tip should be separated from index MCP (open palm)
  const thumbSpread = dist2D(lm[4], lm[5]);
  return thumbSpread > 0.35;
}

/**
 * Thumbs-Up comparison rule (Proposal Table I):
 * Thumb extended upward (tip 4 farther from wrist than IP 3, and higher on Y axis),
 * while the other four fingers (8, 12, 16, 20) are folded into the palm.
 */
export function isThumbsUpPose(rawLandmarks, confidence = 1.0) {
  if (confidence < TRIGGER_CONFIDENCE_MIN) return false;
  const lm = normalizeHandLandmarks(rawLandmarks);
  if (!lm) return false;

  const thumbExtended = normDistFromWrist(lm[4]) > normDistFromWrist(lm[3]) * 1.08;
  const thumbPointingUp = lm[4].y < lm[2].y - 0.25;
  if (!thumbExtended || !thumbPointingUp) return false;

  const foldedFingers = [
    [8, 6],
    [12, 10],
    [16, 14],
    [20, 18],
  ];
  return foldedFingers.every(
    ([tipIdx, pipIdx]) => normDistFromWrist(lm[tipIdx]) < normDistFromWrist(lm[pipIdx]) * 1.02
  );
}

/**
 * Smile comparison rule (V1 FaceMesh, aligned to V2 5-frame & 0.8 confidence protocol).
 */
export function isSmilePose(multiFaceLandmarks) {
  if (!multiFaceLandmarks || multiFaceLandmarks.length === 0) return false;

  for (const lm of multiFaceLandmarks) {
    if (!lm || lm.length < 468) continue;
    const top = lm[13];
    const bottom = lm[14];
    const left = lm[61];
    const right = lm[291];
    const eyeL = lm[33];
    const eyeR = lm[263];
    if (!top || !bottom || !left || !right || !eyeL || !eyeR) continue;

    const faceWidth = Math.hypot(eyeR.x - eyeL.x, eyeR.y - eyeL.y);
    if (faceWidth < 0.03) continue;

    const mouthWidth = Math.hypot(right.x - left.x, right.y - left.y);
    const mouthHeight = Math.hypot(bottom.x - top.x, bottom.y - top.y);
    const smileRatio = mouthWidth / faceWidth;
    const mar = mouthHeight / (mouthWidth + 1e-6);

    // Lip corner upward lift relative to lip center (detects natural closed-mouth smiles)
    const lipCenterY = (top.y + bottom.y) * 0.5;
    const cornersAvgY = (left.y + right.y) * 0.5;
    const cornerLift = (lipCenterY - cornersAvgY) / faceWidth;

    if (
      smileRatio > 0.60 ||
      mar > 0.34 ||
      (smileRatio > 0.55 && mar > 0.18) ||
      (smileRatio > 0.56 && cornerLift > 0.025)
    ) {
      return true;
    }
  }
  return false;
}

// ── Sharpest-of-3 Frame Selection ───────────────────────────

function computeLaplacianVariance(canvas) {
  const sampleW = 320;
  const sampleH = 180;
  const tmp = document.createElement('canvas');
  tmp.width = sampleW;
  tmp.height = sampleH;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(canvas, 0, 0, sampleW, sampleH);
  const { data } = ctx.getImageData(0, 0, sampleW, sampleH);

  // Convert to grayscale float array
  const gray = new Float32Array(sampleW * sampleH);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    gray[p] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }

  // Discrete 3x3 Laplacian kernel [0,1,0; 1,-4,1; 0,1,0]
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < sampleH - 1; y++) {
    const row = y * sampleW;
    for (let x = 1; x < sampleW - 1; x++) {
      const idx = row + x;
      const lap =
        gray[idx - sampleW] +
        gray[idx + sampleW] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return sumSq / count - mean * mean;
}

/**
 * Capture 3 consecutive frames from the live video element and return the
 * sharpest frame (highest Laplacian variance) as a JPEG data URL.
 */
export async function captureSharpestOfThree(videoEl, intervalMs = 55) {
  if (!videoEl || videoEl.readyState < 2) return null;
  const w = videoEl.videoWidth || 1280;
  const h = videoEl.videoHeight || 720;

  let best = null;
  const scores = [];

  for (let i = 0; i < 3; i++) {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoEl, 0, 0, w, h);

    const sharpness = computeLaplacianVariance(canvas);
    scores.push(Number(sharpness.toFixed(2)));
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);

    if (!best || sharpness > best.sharpness) {
      best = { dataUrl, sharpness };
    }
    if (i < 2) {
      await new Promise((r) => setTimeout(r, intervalMs));
    }
  }

  return {
    dataUrl: best.dataUrl,
    sharpnessScore: Number(best.sharpness.toFixed(2)),
    frameScores: scores,
  };
}
