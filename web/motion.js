// Motions as the page keeps them: joints [frames * 30 * 3] in metres, Y up, and global rotations [frames * 30 * 9], row by row.
export const FPS = 30;
export const JOINTS = 30;

const shorts = text => {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return new Int16Array(bytes.buffer);
};

/** A recorded example: millimetres and quaternions (x, y, z, w) in 16 bits. */
export function fromRecording({mm, quat}) {
  const joints = Float32Array.from(shorts(mm), v => v / 1000), q = shorts(quat);
  const rotations = new Float32Array(q.length / 4 * 9);
  for (let i = 0; i < q.length / 4; i++) {
    const n = Math.hypot(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]);
    const [x, y, z, w] = [0, 1, 2, 3].map(k => q[i * 4 + k] / n);
    rotations.set([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], i * 9);
  }
  return {frames: joints.length / JOINTS / 3, joints, rotations};
}

/** The service's answer: an .npz, that is a zip of uncompressed .npy files. */
export function fromNpz(buffer) {
  const view = new DataView(buffer), arrays = {};
  let end = buffer.byteLength - 22;
  while (view.getUint32(end, true) !== 0x06054b50) end--;
  let at = view.getUint32(end + 16, true);
  for (let n = view.getUint16(end + 10, true); n > 0; n--) {
    const nameLength = view.getUint16(at + 28, true), local = view.getUint32(at + 42, true);
    const name = new TextDecoder().decode(new Uint8Array(buffer, at + 46, nameLength));
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    if (['posed_joints.npy', 'global_rot_mats.npy'].includes(name)) {
      const header = new TextDecoder().decode(new Uint8Array(buffer, start + 10, view.getUint16(start + 8, true)));
      if (!header.includes("'<f4'") || !header.includes("'fortran_order': False")) throw Error(`${name}: ${header}`);
      const from = start + 10 + view.getUint16(start + 8, true);
      const count = header.match(/'shape': \(([^)]*)\)/)[1].split(',').filter(s => s.trim()).reduce((a, b) => a * b, 1);
      arrays[name] = new Float32Array(buffer.slice(from, from + count * 4));
    }
    at += 46 + nameLength + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
  }
  const joints = arrays['posed_joints.npy'];
  return {frames: joints.length / JOINTS / 3, joints, rotations: arrays['global_rot_mats.npy']};
}

/** The motion as BVH text in centimetres, for Blender and other 3D programs. skeleton: names, parents and neutral (the T-pose). */
export function toBvh({frames, joints, rotations}, {names, parents, neutral}) {
  const children = names.map((_, j) => parents.flatMap((p, k) => p === j ? [k] : []));
  const offset = j => parents[j] < 0 ? [0, 0, 0] : neutral[j].map((v, k) => (v - neutral[parents[j]][k]) * 100);
  const line = v => v.map(x => x.toFixed(4)).join(' ');
  const order = [], text = ['HIERARCHY'];
  const add = (j, depth) => {
    const tab = '  '.repeat(depth), root = parents[j] < 0;
    order.push(j);
    text.push(`${tab}${root ? 'ROOT' : 'JOINT'} ${names[j]}`, `${tab}{`, `${tab}  OFFSET ${line(offset(j))}`,
      `${tab}  CHANNELS ${root ? '6 Xposition Yposition Zposition' : '3'} Zrotation Xrotation Yrotation`);
    children[j].forEach(k => add(k, depth + 1));
    if (!children[j].length) text.push(`${tab}  End Site`, `${tab}  {`, `${tab}    OFFSET ${line(offset(j).map(v => v / 3))}`, `${tab}  }`);
    text.push(`${tab}}`);
  };
  add(parents.indexOf(-1), 0);
  text.push('MOTION', `Frames: ${frames}`, `Frame Time: ${(1 / FPS).toFixed(6)}`);
  const degrees = 180 / Math.PI;
  for (let f = 0; f < frames; f++) {
    const values = [];
    for (const j of order) {
      const own = (f * JOINTS + j) * 9, up = (f * JOINTS + parents[j]) * 9;
      // In the parent's frame: the parent's rotation turned back, times this one.
      const r = (a, b) => parents[j] < 0 ? rotations[own + a * 3 + b] : [0, 1, 2].reduce((s, k) => s + rotations[up + k * 3 + a] * rotations[own + k * 3 + b], 0);
      if (parents[j] < 0) values.push(...[0, 1, 2].map(k => joints[(f * JOINTS + j) * 3 + k] * 100));
      const x = Math.asin(Math.max(-1, Math.min(1, r(2, 1))));
      // At 90 degrees about X, Z and Y turn about the same axis: Z takes both.
      const [z, y] = Math.abs(r(2, 1)) > 1 - 1e-6 ? [Math.atan2(r(1, 0), r(0, 0)), 0] : [Math.atan2(-r(0, 1), r(1, 1)), Math.atan2(-r(2, 0), r(2, 2))];
      values.push(z * degrees, x * degrees, y * degrees);
    }
    text.push(line(values));
  }
  return text.join('\n') + '\n';
}
