// Fall detection rules — JavaScript port of fall_logic.py (same parameters, same logic).
// Source of truth: https://github.com/mifolotech/fall-detection/blob/main/fall_logic.py
//
// V1 (baseline): torso angle > 60° for 15 consecutive frames.
// V2: lying posture (torso angle or body shape) counted only right after a sudden
//     motion (fast hip drop or torso tilt), plus tracking loss after a sudden motion.

const L_SHOULDER = 11, R_SHOULDER = 12, L_HIP = 23, R_HIP = 24;

export const V1_PARAMS = { angle_threshold: 60.0, confirm_frames: 15, recovery_frames: 15 };

export const V2_PARAMS = {
  angle_threshold: 60.0,   // torso beyond this = lying posture
  angle_max: 181.0,        // above: head below hips (deep bending), not lying
  aspect_threshold: 1.0,   // skeleton width / height above this = lying
  confirm_frames: 15,      // consecutive lying frames to confirm (~0.5 s)
  window_s: 1.0,           // window used to measure speed
  drop_threshold: 0.5,     // hip drop, in body heights, within the window
  rise_threshold: 60.0,    // torso tilt, in degrees, within the window
  memory_s: 1.5,           // max delay between sudden motion and lying posture
  lost_max_frames: 30,     // frames without a person counted during a fall in progress
  lost_after_motion: true, // disappearing right after a sudden motion = fall in progress
  recovery_frames: 15,     // a confirmed alert stays on until 15 upright frames in a row
};

// lm: array of 33 points [x, y, visibility] (normalised), or null
export function torsoAngle(lm) {
  const sx = (lm[L_SHOULDER][0] + lm[R_SHOULDER][0]) / 2, sy = (lm[L_SHOULDER][1] + lm[R_SHOULDER][1]) / 2;
  const hx = (lm[L_HIP][0] + lm[R_HIP][0]) / 2, hy = (lm[L_HIP][1] + lm[R_HIP][1]) / 2;
  return Math.abs(Math.atan2(hx - sx, hy - sy) * 180 / Math.PI);
}

export function bodyBox(lm, frameAspect, minVisibility = 0.5) {
  let pts = lm.filter(p => p[2] >= minVisibility);
  if (pts.length < 6) pts = lm;
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const p of pts) {
    xmin = Math.min(xmin, p[0]); xmax = Math.max(xmax, p[0]);
    ymin = Math.min(ymin, p[1]); ymax = Math.max(ymax, p[1]);
  }
  const w = (xmax - xmin) * frameAspect, h = ymax - ymin;
  return [h > 1e-6 ? w / h : 10.0, h];
}

export class FallDetector {
  constructor(version = "v2", fps = 30.0, frameAspect = 4 / 3, overrides = {}) {
    this.version = version;
    this.p = Object.assign({}, version === "v1" ? V1_PARAMS : V2_PARAMS, overrides);
    this.fps = fps;
    this.frameAspect = frameAspect;
    this.history = [];           // [t, angle, hipY, bodyH]
    this.counter = 0;
    this.lost = 0;
    this.upright = 0;
    this.lastMotionT = -1e9;
    this.fallConfirmed = false;
    this.t = 0.0;
  }

  update(lm, t = null) {
    this.t = t !== null ? t : this.t + 1 / this.fps;
    return this.version === "v1" ? this._updateV1(lm) : this._updateV2(lm);
  }

  _updateV1(lm) {
    let angle = null;
    if (lm !== null) {
      angle = torsoAngle(lm);
      if (angle > this.p.angle_threshold) {
        this.counter += 1;
        this.upright = 0;
      } else {
        this.counter = 0;
        this._recover();
      }
      if (this.counter >= this.p.confirm_frames) this.fallConfirmed = true;
    }
    return this._state(lm, { angle });
  }

  _updateV2(lm) {
    const p = this.p;
    if (lm === null) {
      const inProgress = this.counter > 0 ||
        (p.lost_after_motion && this.t - this.lastMotionT <= p.memory_s);
      if (inProgress && this.lost < p.lost_max_frames) {
        this.lost += 1;
        this.counter += 1;
        if (this.counter >= p.confirm_frames) this.fallConfirmed = true;
      }
      return this._state(null);
    }

    this.lost = 0;
    const angle = torsoAngle(lm);
    const [aspect, bodyH] = bodyBox(lm, this.frameAspect);
    const hipY = (lm[L_HIP][1] + lm[R_HIP][1]) / 2;

    while (this.history.length && this.t - this.history[0][0] > p.window_s) this.history.shift();
    let drop = 0.0, rise = 0.0;
    for (const [, a0, y0, h0] of this.history) {
      if (h0 > 1e-6) drop = Math.max(drop, (hipY - y0) / h0);
      rise = Math.max(rise, angle - a0);
    }
    this.history.push([this.t, angle, hipY, bodyH]);

    const fast = drop >= p.drop_threshold || rise >= p.rise_threshold;
    if (fast) this.lastMotionT = this.t;

    const lying = (p.angle_threshold < angle && angle < p.angle_max) || aspect > p.aspect_threshold;
    const recentMotion = this.t - this.lastMotionT <= p.memory_s;

    if (lying) {
      this.upright = 0;
      if (this.counter > 0 || recentMotion) this.counter += 1;
    } else {
      this.counter = 0;
      this._recover();
    }
    if (this.counter >= p.confirm_frames) this.fallConfirmed = true;
    return this._state(lm, { angle, aspect, drop, rise, fast, lying });
  }

  _recover() {
    this.upright += 1;
    if (this.upright >= this.p.recovery_frames) this.fallConfirmed = false;
  }

  _state(lm, extra = {}) {
    let status;
    if (this.fallConfirmed) status = "FALL DETECTED";
    else if (lm === null) status = this.counter > 0 ? "Possible fall..." : "No person detected";
    else if (this.counter > 0) status = "Possible fall...";
    else status = "Standing";
    return Object.assign({
      status, counter: this.counter, confirm_frames: this.p.confirm_frames,
      fall: this.fallConfirmed, angle: null, aspect: null, drop: 0.0, rise: 0.0,
      fast: false, lying: false,
    }, extra);
  }
}

// Runs the detector over a landmark sequence; returns the time (s) of the first alert, or null.
export function runOnLandmarks(sequence, fps, frameAspect, version = "v2", overrides = {}) {
  const det = new FallDetector(version, fps, frameAspect, overrides);
  for (let i = 0; i < sequence.length; i++) {
    if (det.update(sequence[i], i / fps).fall) return i / fps;
  }
  return null;
}
