// Draws one motion as a stick figure that can be turned, on a canvas. The camera follows the body.
import {JOINTS} from './motion.js';

const TILT = .28; // how much of the floor's depth shows
const GRID = .5; // metres
const SMOOTH = 8; // frames to each side the camera's path is averaged over
const arm = side => [['Chest', `${side}Shoulder`, `${side}Arm`, `${side}ForeArm`, `${side}Hand`, `${side}HandMiddleEnd`], [`${side}Hand`, `${side}HandThumbEnd`], ['Hips', `${side}Leg`, `${side}Shin`, `${side}Foot`, `${side}ToeBase`]];
const CHAINS = [['body', ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head']], ...arm('Left').map(c => ['left', c]), ...arm('Right').map(c => ['right', c])];

/** What drawing needs besides the motion: the camera's path, and how far and how high the body reaches from it. */
export function framed(motion) {
  const {frames, joints} = motion, path = [];
  let reach = .6, top = 1.8;
  for (let f = 0; f < frames; f++) {
    const from = Math.max(0, f - SMOOTH), to = Math.min(frames - 1, f + SMOOTH);
    let x = 0, z = 0;
    for (let g = from; g <= to; g++) { x += joints[g * JOINTS * 3]; z += joints[g * JOINTS * 3 + 2]; }
    path.push([x / (to - from + 1), z / (to - from + 1)]);
    for (let j = 0; j < JOINTS; j++) {
      const k = (f * JOINTS + j) * 3;
      reach = Math.max(reach, Math.hypot(joints[k] - path[f][0], joints[k + 2] - path[f][1]));
      top = Math.max(top, joints[k + 1]);
    }
  }
  return {...motion, path, reach, top};
}

/** motion: framed(), shown at frame time (a fraction counts) from angle yaw; reach and top are shared by stages side by side. */
export function draw(canvas, names, motion, time, yaw, {reach, top}) {
  const w = canvas.clientWidth, h = canvas.clientHeight, density = devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * density) || canvas.height !== Math.round(h * density)) {
    canvas.width = Math.round(w * density);
    canvas.height = Math.round(h * density);
  }
  const g = canvas.getContext('2d'), css = getComputedStyle(canvas), color = name => css.getPropertyValue(`--${name}`);
  g.setTransform(density, 0, 0, density, 0, 0);
  g.clearRect(0, 0, w, h);
  if (!motion) return;
  const {frames, joints, path} = motion, index = n => names.indexOf(n);
  const f0 = Math.min(frames - 1, Math.floor(time)), f1 = Math.min(frames - 1, f0 + 1), q = time - f0, cos = Math.cos(yaw), sin = Math.sin(yaw);
  const [mx, mz] = [0, 1].map(k => path[f0][k] * (1 - q) + path[f1][k] * q);
  const scale = Math.min((w - 16) / (2 * reach), (h - 24) / (top + 2 * reach * TILT)), base = h - 10 - reach * TILT * scale;
  const place = (x, y, z) => {
    const across = (x - mx) * cos - (z - mz) * sin, near = (x - mx) * sin + (z - mz) * cos;
    return [w / 2 + across * scale, base + near * TILT * scale - y * scale, near];
  };
  const line = (...points) => points.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]));

  g.fillStyle = color('floor');
  g.beginPath();
  g.ellipse(w / 2, base, reach * scale, reach * scale * TILT, 0, 0, 7);
  g.fill();
  g.save();
  g.clip();
  g.strokeStyle = color('grid');
  g.lineWidth = 1.5;
  g.beginPath();
  const cells = Math.ceil(reach / GRID) + 1, far = reach + 1;
  for (let n = -cells; n <= cells; n++) {
    const x = (Math.round(mx / GRID) + n) * GRID, z = (Math.round(mz / GRID) + n) * GRID;
    line(place(x, 0, mz - far), place(x, 0, mz + far));
    line(place(mx - far, 0, z), place(mx + far, 0, z));
  }
  g.stroke();
  g.strokeStyle = color('body');
  g.globalAlpha = .4;
  g.lineWidth = 2;
  g.beginPath();
  line(...Array.from({length: f0 + 1}, (_, f) => place(joints[f * JOINTS * 3], 0, joints[f * JOINTS * 3 + 2])));
  g.stroke();
  g.restore();

  const at = Array.from({length: JOINTS}, (_, j) => place(...[0, 1, 2].map(k => joints[(f0 * JOINTS + j) * 3 + k] * (1 - q) + joints[(f1 * JOINTS + j) * 3 + k] * q)));
  g.lineCap = g.lineJoin = 'round';
  const parts = CHAINS.flatMap(([kind, chain]) => chain.slice(1).map((name, i) => {
    const a = at[index(chain[i])], b = at[index(name)];
    return [(a[2] + b[2]) / 2, () => {
      g.strokeStyle = color(kind);
      g.lineWidth = Math.max(2.5, (kind === 'body' ? .085 : .06) * scale);
      g.beginPath();
      line(a, b);
      g.stroke();
    }];
  }));
  const head = at[index('Head')], eyes = [at[index('LeftEye')], at[index('RightEye')]], eye = [0, 1, 2].map(k => (eyes[0][k] + eyes[1][k]) / 2), size = .115 * scale;
  parts.push([head[2] + .05, () => {
    g.fillStyle = color('body');
    g.beginPath();
    g.arc((head[0] + eye[0]) / 2, (head[1] + eye[1]) / 2 - size * .35, size, 0, 7);
    g.fill();
    if (eye[2] < head[2] - .02) return; // looking away
    g.fillStyle = color('floor');
    for (const e of eyes) {
      g.beginPath();
      g.arc(e[0], e[1], Math.max(1, size * .17), 0, 7);
      g.fill();
    }
  }]);
  parts.sort((a, b) => a[0] - b[0]).forEach(p => p[1]());
}
