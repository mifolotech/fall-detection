// Fall detection demo — everything runs in the browser (MediaPipe Tasks Vision, WebAssembly, CPU).
import { FilesetResolver, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
import { FallDetector } from "./fall_logic.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";
const WIDTH = 640;          // processing / display width
const MAX_SECONDS = 20;     // longer videos are cut
const UR_CREDIT = "Video: UR Fall Detection Dataset (Kwolek & Kepski, 2014) - CC BY-NC-SA 4.0";
const GREEN = "rgb(0,255,0)", ORANGE = "rgb(255,165,0)", RED = "rgb(255,0,0)", GREY = "rgb(128,128,128)";

const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const video = $("video");
const work = document.createElement("canvas"), wctx = work.getContext("2d", { willReadFrequently: true });

let fileset = null, modelBuffer = null, landmarker = null, lastTs = 0;
let spare = null;
let tsBase = 0;                     // timestamp origin of the current video (ms)                   // next landmarker, prepared in the background
let runId = 0;                      // cancels a running analysis when the source changes
let clip = null;                    // { landmarks[], fps, aspect, isUR, n, states[], firstFall, cut }
let webcamStream = null;

const version = () => document.querySelector('input[name="version"]:checked').value;
const setStatus = txt => { $("status").textContent = txt; };

// ─── Model ──────────────────────────────────────────────────────────────────
async function init() {
  setControlsEnabled(false);
  try {
    fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    modelBuffer = new Uint8Array(await (await fetch(MODEL_URL)).arrayBuffer());
    setStatus("Warming up the pose model…");
    await (spare = createWarmLandmarker());
    setStatus("Ready. Choose an example, upload a video, or start your webcam.");
    drawPlaceholder();
    setControlsEnabled(true);
    // Preload the example videos so the first analysis does not wait for the network
    document.querySelectorAll("#examples button").forEach(b => fetch(b.dataset.src).catch(() => {}));
  } catch (e) {
    console.error(e);
    setStatus("Could not load the pose model. Check your connection and reload the page.");
  }
}

// Creates a landmarker and runs it once on a blank image, so its first real frame is fast.
async function createWarmLandmarker() {
  const lmk = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetBuffer: modelBuffer, delegate: "CPU" },
    runningMode: "VIDEO",
    numPoses: 1,
  });
  const blank = document.createElement("canvas");
  blank.width = WIDTH; blank.height = 480;
  blank.getContext("2d").fillRect(0, 0, WIDTH, 480);
  lastTs += 1;
  lmk.detectForVideo(blank, lastTs);
  return lmk;
}

async function newLandmarker() {
  // A fresh landmarker per video, like the Python version (no tracking carried over).
  // The next one is prepared in the background, so switching videos stays fast.
  if (landmarker) landmarker.close();
  landmarker = await (spare || createWarmLandmarker());
  spare = null;
  tsBase = lastTs + 1000;
}

// Prepares the next landmarker only when the CPU is free (after an analysis or playback),
// so it never competes with the current analysis.
function prepareSpare() {
  if (spare) return;
  const start = () => { if (!spare) spare = createWarmLandmarker(); };
  if ("requestIdleCallback" in window) requestIdleCallback(start, { timeout: 3000 }); else setTimeout(start, 500);
}

// tsMs: time of the frame within the current video (ms). MediaPipe uses the real spacing
// between frames to smooth the skeleton, so it must match the video timing.
function detect(source, tsMs) {
  const ts = Math.max(tsBase + tsMs, lastTs + 1);    // must keep increasing
  lastTs = ts;
  const res = landmarker.detectForVideo(source, ts);
  const lm = res.landmarks && res.landmarks[0];
  return lm ? lm.map(p => [p.x, p.y, p.visibility ?? 1]) : null;
}

// ─── Drawing (same overlay as the Python project) ───────────────────────────
function drawSkeleton(lm, color) {
  const w = canvas.width, h = canvas.height;
  const pts = lm.map(p => [p[0] * w, p[1] * h]);
  ctx.lineWidth = 2; ctx.strokeStyle = color;
  for (const c of PoseLandmarker.POSE_CONNECTIONS) {
    ctx.beginPath(); ctx.moveTo(...pts[c.start]); ctx.lineTo(...pts[c.end]); ctx.stroke();
  }
  ctx.fillStyle = "rgb(0,255,255)";
  for (const p of pts) { ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, 2 * Math.PI); ctx.fill(); }
  const mid = (a, b) => [(pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2];
  ctx.lineWidth = 3; ctx.strokeStyle = "rgb(255,255,0)";
  ctx.beginPath(); ctx.moveTo(...mid(11, 12)); ctx.lineTo(...mid(23, 24)); ctx.stroke();
}

function drawPanel(state, color, t, ver, credit) {
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "rgba(0,0,0,0.55)"; ctx.fillRect(0, 0, w, 105);
  ctx.fillStyle = color; ctx.font = "bold 28px system-ui, sans-serif"; ctx.textBaseline = "alphabetic";
  ctx.fillText(state.status, 12, 38);
  ctx.fillStyle = "#fff"; ctx.font = "14px system-ui, sans-serif";
  let line = `Torso angle: ${state.angle !== null ? state.angle.toFixed(1) + " deg" : "--"}`;
  if (ver === "v2") {
    line += `   Body W/H: ${state.aspect !== null ? state.aspect.toFixed(2) : "--"}   Hip drop: ${state.drop.toFixed(2)}`;
    if (state.fast) line += "   FAST";
  }
  ctx.fillText(line, 12, 64);
  const n = state.counter, total = state.confirm_frames;
  ctx.fillText(`Fall frames: ${n}/${total}`, 12, 93);
  const x0 = 140, y0 = 81, bw = 170, bh = 14;
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 1; ctx.strokeRect(x0, y0, bw, bh);
  ctx.fillStyle = color; ctx.fillRect(x0, y0, bw * Math.min(n / total, 1), bh);
  ctx.fillStyle = "#fff";
  if (t !== null) ctx.fillText(`t = ${t.toFixed(2)} s`, w - 110, 30);
  ctx.fillStyle = "#c8c8c8"; ctx.fillText(`${ver.toUpperCase()} | CPU | in-browser`, w - 175, 93);
  if (state.fall) { ctx.strokeStyle = RED; ctx.lineWidth = 8; ctx.strokeRect(4, 4, w - 8, h - 8); }
  if (credit) { ctx.fillStyle = "#fff"; ctx.font = "11px system-ui, sans-serif"; ctx.fillText(credit, 8, h - 8); }
}

function colorFor(state, lm) {
  if (state.fall) return RED;
  if (state.counter > 0) return ORANGE;
  return lm ? GREEN : GREY;
}

function drawPlaceholder() {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#888"; ctx.font = "18px system-ui, sans-serif"; ctx.textAlign = "center";
  ctx.fillText("Choose a video to start", canvas.width / 2, canvas.height / 2);
  ctx.textAlign = "start";
}

// Copies the current video frame (RGB half for UR Fall videos) to the work and display canvases.
function grabFrame(isUR) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const sx = isUR ? vw / 2 : 0, sw = isUR ? vw / 2 : vw;
  wctx.drawImage(video, sx, 0, sw, vh, 0, 0, work.width, work.height);
  ctx.drawImage(work, 0, 0);
}

function sizeCanvases(vw, vh, isUR) {
  const srcW = isUR ? vw / 2 : vw;
  const h = Math.round(vh * WIDTH / srcW / 2) * 2;
  for (const c of [canvas, work]) { c.width = WIDTH; c.height = h; }
}

// ─── Recorded video: analyse every frame, then play the annotated result ────
function once(el, ev) { return new Promise(r => el.addEventListener(ev, r, { once: true })); }

// Waits for an event, but never longer than `ms` (some browsers occasionally skip "seeked").
function onceOrTimeout(el, ev, ms) {
  return new Promise(resolve => {
    const done = () => { clearTimeout(timer); el.removeEventListener(ev, done); resolve(); };
    const timer = setTimeout(done, ms);
    el.addEventListener(ev, done, { once: true });
  });
}

// Lets the browser repaint (progress, canvas) between two heavy frames.
const nextPaint = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));

async function estimateFps() {
  // Measures the frame rate from a short muted playback; falls back to 30 fps.
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) return 30;
  const times = [];
  await new Promise(resolve => {
    const step = (_, meta) => {
      times.push(meta.mediaTime);
      if (times.length < 12) video.requestVideoFrameCallback(step); else resolve();
    };
    video.requestVideoFrameCallback(step);
    video.play().catch(resolve);
    setTimeout(resolve, 1500);
  });
  video.pause();
  const d = [];
  for (let i = 1; i < times.length; i++) if (times[i] > times[i - 1]) d.push(times[i] - times[i - 1]);
  if (d.length < 4) return 30;
  d.sort((a, b) => a - b);
  const fps = 1 / d[Math.floor(d.length / 2)];
  return fps >= 5 && fps <= 120 ? fps : 30;
}

async function loadVideo(src, knownFps) {
  stopWebcam();
  const id = ++runId;
  clip = null;
  $("report").hidden = true; $("player").hidden = true;
  setControlsEnabled(false);
  setStatus("Loading video…");
  video.srcObject = null;
  // Hugging Face serves the example videos from its CDN (another origin, with CORS allowed):
  // without this, the browser forbids reading the frames ("tainted canvas").
  video.crossOrigin = "anonymous";
  video.src = src;
  video.load();
  await once(video, "loadeddata");
  if (id !== runId) return;

  const vw = video.videoWidth, vh = video.videoHeight;
  const isUR = vw / vh >= 2.5;                 // UR Fall: depth | RGB side by side
  sizeCanvases(vw, vh, isUR);
  const fps = knownFps || await estimateFps();
  const duration = Math.min(video.duration || 0, MAX_SECONDS);
  const n = Math.max(1, Math.floor(duration * fps));
  setStatus("Preparing the pose model…");
  try {
    await newLandmarker();
  } catch (e) {
    console.error(e);
    setStatus("Could not prepare the pose model. Please reload the page.");
    setControlsEnabled(true);
    return;
  }
  if (id !== runId) return;

  const hasRVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
  const landmarks = hasRVFC ? await analyseSequential(id, isUR, fps, n)
                            : await analyseBySeeking(id, isUR, fps, n);
  if (!landmarks || id !== runId) return;
  clip = { landmarks, fps, aspect: work.width / work.height, isUR, n, cut: (video.duration || 0) > MAX_SECONDS };
  computeStates();
  setControlsEnabled(true);
  $("player").hidden = false; $("stop").hidden = true; $("play").hidden = false;
  showReport();
  setStatus("Done — playing the annotated result (all computed on your device).");
  playClip();
}

// Plays the video and analyses each new frame as it is presented: every frame is
// decoded once, in order (much faster than seeking frame by frame).
async function analyseSequential(id, isUR, fps, n) {
  const landmarks = new Array(n).fill(undefined);
  let processed = 0;
  video.onplay = null;
  video.playbackRate = 1;
  if (video.currentTime > 0) {
    const seeked = onceOrTimeout(video, "seeked", 2000);
    video.currentTime = 0;
    await seeked;
  }
  await new Promise(resolve => {
    let finished = false;
    const finish = () => { if (!finished) { finished = true; video.pause(); resolve(); } };
    const resume = () => video.play().catch(e => { if (e.name !== "AbortError") finish(); });
    const onFrame = (_, meta) => {
      if (finished) return;
      if (id !== runId) return finish();
      video.pause();                               // hold this frame while we analyse it
      const i = Math.round(meta.mediaTime * fps);
      if (i >= 0 && i < n && landmarks[i] === undefined) {
        grabFrame(isUR);
        const lm = detect(work, i * 1000 / fps);
        landmarks[i] = lm;
        processed++;
        if (lm) drawSkeleton(lm, GREEN);
        setStatus(`Analysing on your device… ${Math.round((i + 1) / n * 100)}% (frame ${i + 1} / ${n})`);
      }
      if (i >= n - 1 || video.ended) return finish();
      video.requestVideoFrameCallback(onFrame);
      resume();
    };
    video.addEventListener("ended", finish, { once: true });
    video.requestVideoFrameCallback(onFrame);
    resume();
  });
  if (id !== runId) return null;
  // Rare frames the browser skipped: reuse the previous result
  let prev = null;
  for (let i = 0; i < n; i++) {
    if (landmarks[i] === undefined) landmarks[i] = prev; else prev = landmarks[i];
  }
  if (processed < n) console.info(`Analysed ${processed}/${n} frames (others reused the previous frame).`);
  return landmarks;
}

// Fallback for browsers without requestVideoFrameCallback: seek to each frame.
async function analyseBySeeking(id, isUR, fps, n) {
  const landmarks = [];
  for (let i = 0; i < n; i++) {
    if (id !== runId) return null;
    const target = Math.min((i + 0.5) / fps, video.duration - 0.001);
    const seeked = onceOrTimeout(video, "seeked", 1000);
    video.currentTime = target;
    await seeked;
    if (id !== runId) return null;
    grabFrame(isUR);
    const lm = detect(work, i * 1000 / fps);
    landmarks.push(lm);
    if (lm) drawSkeleton(lm, GREEN);
    setStatus(`Analysing on your device… ${Math.round((i + 1) / n * 100)}% (frame ${i + 1} / ${n})`);
    await nextPaint();
  }
  return landmarks;
}

function computeStates() {
  const det = new FallDetector(version(), clip.fps, clip.aspect);
  clip.states = []; clip.firstFall = null;
  clip.landmarks.forEach((lm, i) => {
    const s = det.update(lm, i / clip.fps);
    if (s.fall && clip.firstFall === null) clip.firstFall = i / clip.fps;
    clip.states.push(s);
  });
}

function renderClipFrame(i) {
  grabFrame(clip.isUR);
  const lm = clip.landmarks[i], s = clip.states[i], color = colorFor(s, lm);
  if (lm) drawSkeleton(lm, color);
  drawPanel(s, color, i / clip.fps, version(), clip.isUR ? UR_CREDIT : null);
}

function playClip() {
  if (!clip) return;
  const id = runId;
  video.currentTime = 0;
  video.play();
  $("play").textContent = "⏸ Pause";
  const tick = () => {
    if (id !== runId || !clip) return;
    const i = Math.min(Math.floor(video.currentTime * clip.fps), clip.n - 1);
    renderClipFrame(i);
    if (video.ended || video.currentTime >= clip.n / clip.fps) {
      video.pause(); renderClipFrame(clip.n - 1); $("play").textContent = "↻ Replay"; prepareSpare(); return;
    }
    if (!video.paused) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  video.onplay = () => requestAnimationFrame(tick);
}

function showReport() {
  const ver = version().toUpperCase();
  const seen = clip.landmarks.filter(Boolean).length / clip.n;
  const verdict = clip.firstFall !== null
    ? `🔴 FALL DETECTED at ${clip.firstFall.toFixed(2)} s`
    : "🟢 No fall detected";
  let html = `<div class="verdict">${verdict}</div><ul>
    <li>Version: <strong>${ver}</strong></li>
    <li>Frames analysed: ${clip.n} (${(clip.n / clip.fps).toFixed(1)} s${clip.cut ? ", cut to the first 20 s" : ""})</li>
    <li>Person detected in ${Math.round(seen * 100)}% of frames</li>
    <li>All processing done on your device — nothing was uploaded</li></ul>`;
  if (seen < 0.5) html += `<p>⚠️ The person was often not detected. It works best with the <strong>whole body</strong> visible, filmed from the front or the side.</p>`;
  $("report").innerHTML = html;
  $("report").hidden = false;
}

// ─── Live webcam ────────────────────────────────────────────────────────────
async function startWebcam() {
  const id = ++runId;
  clip = null;
  $("report").hidden = true;
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (e) {
    setStatus("Webcam not available (permission denied or no camera).");
    return;
  }
  video.src = ""; video.srcObject = webcamStream;
  await video.play();
  sizeCanvases(video.videoWidth, video.videoHeight, false);
  await newLandmarker();
  const det = new FallDetector(version(), 30, work.width / work.height);
  $("player").hidden = false; $("play").hidden = true; $("stop").hidden = false;
  setStatus("Live: stand 2–3 m away so your whole body is visible. Nothing leaves your device.");
  const t0 = performance.now();
  const tick = () => {
    if (id !== runId || !webcamStream) return;
    grabFrame(false);
    const now = performance.now();
    const lm = detect(work, now - t0);
    const s = det.update(lm, (now - t0) / 1000);
    const color = colorFor(s, lm);
    if (lm) drawSkeleton(lm, color);
    drawPanel(s, color, (now - t0) / 1000, version(), null);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function stopWebcam() {
  if (!webcamStream) return;
  webcamStream.getTracks().forEach(t => t.stop());
  webcamStream = null; video.srcObject = null;
  $("stop").hidden = true;
  prepareSpare();
}

// ─── UI wiring ──────────────────────────────────────────────────────────────
function setControlsEnabled(on) {
  document.querySelectorAll("#examples button, #webcam, #upload, #play").forEach(b => { b.disabled = !on; });
}

document.querySelectorAll("#examples button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#examples button").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  loadVideo(b.dataset.src, 30);
}));
$("upload").addEventListener("change", e => {
  const f = e.target.files[0];
  if (f) { document.querySelectorAll("#examples button").forEach(x => x.classList.remove("active")); loadVideo(URL.createObjectURL(f), null); }
});
$("webcam").addEventListener("click", startWebcam);
$("stop").addEventListener("click", () => { runId++; stopWebcam(); setStatus("Webcam stopped."); });
$("play").addEventListener("click", () => {
  if (!clip) return;
  if (video.paused) { if (video.ended || $("play").textContent.includes("Replay")) playClip(); else { video.play(); $("play").textContent = "⏸ Pause"; } }
  else { video.pause(); $("play").textContent = "▶ Play"; }
});
document.querySelectorAll('input[name="version"]').forEach(r => r.addEventListener("change", () => {
  if (clip) { computeStates(); showReport(); renderClipFrame(Math.min(Math.floor(video.currentTime * clip.fps), clip.n - 1)); }
}));

init();
