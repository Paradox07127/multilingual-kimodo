// Shows one motion as a robot that can be turned, on a canvas. The camera follows the body.
import {JOINTS} from './motion.js';
import {Robot} from './robot.js';

const PITCH = .16;
const SMOOTH = 8; // frames to each side the camera's path is averaged over
const GAZE = .62; // radians from the way the face looks up to the line from the head's joint to the eyes
const robots = new WeakMap(); // canvas: its Robot

const add = (a, b, k = 1) => a.map((v, i) => v + b[i] * k);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = v => { const n = Math.hypot(...v) || 1; return v.map(x => x / n); };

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

/** The robot's joints, see robot.js, from the skeleton's, given by name. */
function pose(at) {
  const both = make => ({left: make('Left', 1), right: make('Right', -1)}), skull = add(at('LeftEye'), at('RightEye')).map(v => v / 2);
  const across = unit(add(at('LeftEye'), at('RightEye'), -1)), up = unit(add(skull, at('Head'), -1));
  return {
    hips: at('Hips'), waist: at('Spine2'), neck: at('Neck1'), skull,
    gaze: up.map((v, i) => v * Math.cos(GAZE) + cross(across, up)[i] * Math.sin(GAZE)),
    eye: both(s => at(`${s}Eye`)), shoulder: both(s => at(`${s}Arm`)), elbow: both(s => at(`${s}ForeArm`)), wrist: both(s => at(`${s}Hand`)),
    hip: both(s => at(`${s}Leg`)), knee: both(s => at(`${s}Shin`)), ankle: both(s => at(`${s}Foot`)),
    // The skeleton has no heel: it is under the ankle, as far down as the toes, and a little behind.
    ...foot(both, at),
    hand: both(s => {
      const wrist = at(`${s}Hand`), along = unit(add(at(`${s}HandMiddleEnd`), wrist, -1)), thumb = add(at(`${s}HandThumbEnd`), wrist, -1);
      const lean = along.reduce((sum, v, i) => sum + v * thumb[i], 0), across = unit(add(thumb, along, -lean));
      // The skeleton has the ends of the thumb and the middle finger only; the others lie beside that one.
      const finger = (aside, length) => [.095, .095 + length / 2, .095 + length].map(far => add(add(wrist, along, far), across, aside));
      return {across, along, fingers: [[add(add(wrist, along, .035), across, .03), add(add(wrist, along, .07), across, .05), at(`${s}HandThumbEnd`)],
        finger(.03, .07), finger(.01, .085), finger(-.01, .075), finger(-.03, .055)]};
    }),
  };
}

function foot(both, at) {
  const sole = both(s => {
    const ankle = at(`${s}Foot`), ball = at(`${s}ToeBase`), shin = unit(add(at(`${s}Shin`), ankle, -1)), ahead = add(ball, ankle, -1);
    const down = shin.reduce((sum, v, i) => sum + v * ahead[i], 0), forward = unit(add(ahead, shin, -down));
    return {heel: add(add(ankle, shin, Math.min(down, -.04)), forward, -.04), toe: add(ball, forward, .05)};
  });
  return {heel: {left: sole.left.heel, right: sole.right.heel}, toe: {left: sole.left.toe, right: sole.right.toe}};
}

/** motion: framed(), shown at frame time (a fraction counts) from angle yaw; reach and top are shared by stages side by side. */
export function draw(canvas, names, motion, time, yaw, {reach, top}) {
  if (!robots.has(canvas)) robots.set(canvas, new Robot(canvas));
  const view = {yaw, pitch: PITCH, ground: 0, reach: reach + .5, target: [0, top / 2, 0], half: Math.max(top / 2 + .2, (reach + .1) * canvas.clientHeight / canvas.clientWidth)};
  if (!motion) return robots.get(canvas).draw(null, view);
  const {frames, joints, path} = motion, f0 = Math.min(frames - 1, Math.floor(time)), f1 = Math.min(frames - 1, f0 + 1), q = time - f0;
  const at = name => [0, 1, 2].map(k => { const j = names.indexOf(name) * 3 + k; return joints[f0 * JOINTS * 3 + j] * (1 - q) + joints[f1 * JOINTS * 3 + j] * q; });
  const [x, z] = [0, 1].map(k => path[f0][k] * (1 - q) + path[f1][k] * q);
  robots.get(canvas).draw(pose(at), {...view, target: [x, top / 2, z]});
}
