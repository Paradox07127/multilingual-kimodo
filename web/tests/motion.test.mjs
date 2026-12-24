// node --test web/tests
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {FPS, JOINTS, fromNpz, fromRecording, toBvh} from '../motion.js';

const read = name => JSON.parse(readFileSync(new URL(`../examples/${name}.json`, import.meta.url)));
const skeleton = read('skeleton');

/** Joint positions in metres that a 3D program gets from BVH text: {name: [x, y, z]} for every frame. */
function play(bvh) {
  const [head, body] = bvh.split('MOTION\n'), stack = [], order = [];
  let joint;
  for (const line of head.split('\n').map(l => l.trim())) {
    const [word, ...rest] = line.split(' ');
    if (word === 'ROOT' || word === 'JOINT') joint = {name: rest[0], up: stack.at(-1)};
    else if (word === 'End') joint = {};
    else if (word === '{') stack.push(joint);
    else if (word === '}') stack.pop();
    else if (word === 'OFFSET') stack.at(-1).offset = rest.map(Number);
    else if (word === 'CHANNELS') order.push(stack.at(-1));
  }
  const times = (a, b) => a.map(r => [0, 1, 2].map(k => r[0] * b[0][k] + r[1] * b[1][k] + r[2] * b[2][k]));
  return body.trim().split('\n').slice(2).map(line => {
    const v = line.split(' ').map(Number), at = {};
    for (const j of order) {
      const move = j.up ? [0, 0, 0] : v.splice(0, 3);
      const [z, x, y] = v.splice(0, 3).map(d => d * Math.PI / 180), {sin: s, cos: c} = Math;
      const turn = times(times([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]], [[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]]), [[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]);
      j.turn = j.up ? times(j.up.turn, turn) : turn;
      j.at = j.up ? j.up.at.map((p, k) => p + j.up.turn[k].reduce((sum, t, i) => sum + t * j.offset[i], 0)) : move;
      at[j.name] = j.at.map(p => p / 100);
    }
    return at;
  });
}

test('the BVH file moves its joints to where the recording has them', () => {
  for (const model of ['kimodo', 'ardy']) {
    const motion = fromRecording(read(`${model}-1`)['multilingual/zh']);
    const frames = play(toBvh(motion, skeleton));
    assert.equal(frames.length, motion.frames);
    let worst = 0;
    frames.forEach((at, f) => skeleton.names.forEach((name, j) => at[name].forEach((p, k) => {
      worst = Math.max(worst, Math.abs(p - motion.joints[(f * JOINTS + j) * 3 + k]));
    })));
    assert.ok(worst < .01, `${model}: ${worst} m`);
  }
});

test('a limb turned by exactly 90 degrees about X, where two of the angles merge, keeps its direction', () => {
  const [c, s] = [Math.SQRT1_2, Math.SQRT1_2], [d, e] = [Math.sqrt(3) / 2, .5]; // 45 degrees about Z, 90 about X, 30 about Y
  const turn = [c * d - s * e, 0, c * e + s * d, s * d + c * e, 0, s * e - c * d, 0, 1, 0].map(Math.fround);
  const arm = skeleton.names.map((n, j) => { for (let k = j; k >= 0; k = skeleton.parents[k]) if (skeleton.names[k] === 'LeftArm') return true; return false; });
  const rotations = Float32Array.from(arm.flatMap(inside => inside ? turn : [1, 0, 0, 0, 1, 0, 0, 0, 1]));
  const [at] = play(toBvh({frames: 1, joints: new Float32Array(JOINTS * 3), rotations}, skeleton));
  const [shoulder, elbow] = ['LeftArm', 'LeftForeArm'].map(n => skeleton.neutral[skeleton.names.indexOf(n)]), bone = elbow.map((v, k) => v - shoulder[k]);
  [0, 1, 2].forEach(k => assert.ok(Math.abs(at.LeftForeArm[k] - at.LeftArm[k] - [0, 1, 2].reduce((sum, i) => sum + turn[k * 3 + i] * bone[i], 0)) < .001));
});

test('every recording is whole: four seconds, a body on the ground, three languages, both encoders', () => {
  const index = read('index');
  for (const model of ['kimodo', 'ardy'])
    index.sentences.forEach((sentence, i) => {
      const clips = read(`${model}-${i}`);
      assert.deepEqual(Object.keys(clips).sort(), ['multilingual', 'translating'].flatMap(e => ['en', 'ja', 'zh'].map(l => `${e}/${l}`)));
      for (const clip of Object.values(clips)) {
        const {frames, joints, rotations} = fromRecording(clip);
        assert.equal(frames, index.seconds * FPS);
        assert.equal(rotations.length, frames * JOINTS * 9);
        const low = joints.reduce((least, v, n) => n % 3 === 1 ? Math.min(least, v) : least, 9);
        assert.ok(Math.abs(low) < .3, `${model}-${i}: lowest joint at ${low} m`);
      }
    });
});

test('an .npz as numpy writes it is read back', () => {
  // np.savez(f, fps=30, posed_joints=[1, 2, 30, 3] of 0, 1, 2 ..., global_rot_mats=[1, 2, 30, 3, 3] of ones)
  const file = readFileSync(new URL('two-frames.npz', import.meta.url));
  const motion = fromNpz(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
  assert.equal(motion.frames, 2);
  assert.deepEqual([...motion.joints.slice(0, 4), motion.joints[179]], [0, 1, 2, 3, 179]);
  assert.equal(motion.rotations.length, 540);
});
