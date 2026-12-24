// Draws a robot in the pose of a skeleton, with WebGL 2 and nothing else. Lengths are metres, Y is up.
const VERTEX = `#version 300 es
in vec3 dir;
uniform mat4 view; uniform mat3 axes; uniform vec3 centre, core, squash, light; uniform vec2 radius, taper; uniform float shadow, ground;
out vec3 normal, world;
void main() {
  float top = step(0., dir.y), k = mix(taper.x, taper.y, top);
  vec3 p = sign(dir) * core * vec3(k, 1., k) + mix(radius.x, radius.y, top) * dir * squash;
  world = centre + axes * p;
  normal = axes * normalize(dir / squash);
  if (shadow > 0.) { world -= light * max(0., world.y - ground) / light.y; world.y = ground; }
  gl_Position = view * vec4(world, 1.);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec3 normal, world;
uniform vec3 color, light, eye; uniform float shadow, gloss, glow;
out vec4 result;
void main() {
  if (shadow > 0.) { result = vec4(0., 0., 0., shadow); return; }
  vec3 n = normalize(normal), v = normalize(eye - world), h = normalize(light + v);
  float key = max(0., dot(n, light)), sky = .5 + .5 * n.y, rim = pow(1. - max(0., dot(n, v)), 3.);
  vec3 lit = color * (.34 + .24 * sky + .55 * key) + gloss * pow(max(0., dot(n, h)), 48.) + rim * (.05 + .16 * gloss);
  result = vec4(mix(lit, color, glow), 1.);
}`;
const FLOOR_VERTEX = `#version 300 es
in vec2 at;
uniform mat4 view; uniform vec3 middle; uniform float reach;
out vec2 place;
void main() { place = middle.xz + at * reach; gl_Position = view * vec4(place.x, middle.y, place.y, 1.); }`;
const FLOOR_FRAGMENT = `#version 300 es
precision highp float;
in vec2 place;
uniform vec3 middle, floorColor, gridColor; uniform float reach;
out vec4 result;
void main() {
  vec2 cell = abs(fract(place / .5 - .5) - .5) * .5, wide = max(vec2(.004), fwidth(place));
  float line = max(1. - smoothstep(0., wide.x, cell.x), 1. - smoothstep(0., wide.y, cell.y));
  float far = length(place - middle.xz) / reach, alpha = 1. - smoothstep(.75, 1., far);
  result = vec4(mix(floorColor, gridColor, line) * alpha, alpha);
}`;
const LIGHT = unit([.45, 1, .55]);
const SHELL = [.93, .94, .96], DARK = [.13, .15, .19], VISOR = [.03, .04, .06], EYE = [.55, .92, 1];

const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const less = (a, b) => add(a, b, -1);
const between = (a, b, k = .5) => [0, 1, 2].map(i => a[i] + (b[i] - a[i]) * k);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function unit(v) { const n = Math.hypot(...v) || 1; return v.map(x => x / n); }
/** Axes [x, y, z] whose y is along `y` and whose x is as near `x` as can be. */
const frame = (x, y) => { const up = unit(y), z = unit(cross(x, up)); return [cross(up, z), up, z]; };

/** Directions all over a sphere that never lie in a plane between two axes, so that the vertex shader can pull it apart there. */
function sphere() {
  const near = 1e-4, turns = [], tilts = [], vertices = [], faces = [];
  for (let q = 0; q < 4; q++) for (let i = 0; i <= 7; i++) turns.push((q + Math.min(1 - near, Math.max(near, i / 7))) * Math.PI / 2);
  for (let q = -1; q < 1; q++) for (let i = 0; i <= 7; i++) tilts.push((q + Math.min(1 - near, Math.max(near, i / 7))) * Math.PI / 2);
  for (const b of tilts) for (const a of turns) vertices.push(Math.cos(b) * Math.cos(a), Math.sin(b), Math.cos(b) * Math.sin(a));
  const n = turns.length;
  for (let j = 0; j < tilts.length - 1; j++) for (let i = 0; i < n; i++) {
    const a = j * n + i, b = j * n + (i + 1) % n;
    faces.push(a, a + n, b, b, a + n, b + n);
  }
  return [new Float32Array(vertices), new Uint16Array(faces)];
}

/** The robot's parts for one pose. `p` has the joints hips, waist, neck, skull (between the eyes), gaze (the way the face looks) and, as
 *  {left, right}, eye, shoulder, elbow, wrist, hip, knee, ankle, heel, toe and hand: {across, along, fingers}; the hand's across points to
 *  its thumb, along to its knuckles, and fingers are lists of points from the knuckle to the tip. `side` has a color each for left and right. */
function parts(p, side) {
  const list = [];
  const limb = (a, b, from, to, color, more) => {
    const along = less(b, a), length = Math.hypot(...along);
    list.push({centre: between(a, b), axes: frame(Math.abs(along[0]) > .9 * length ? [0, 0, 1] : [1, 0, 0], along), core: [0, length / 2, 0], radius: [from, to], color, ...more});
  };
  const cut = (a, b, from, to, ...rest) => limb(between(a, b, from), between(a, b, to), ...rest);
  const box = (centre, axes, half, round, color, more) => list.push({centre, axes, core: half.map(h => h - round), radius: [round, round], color, ...more});
  const ball = (at, size, color, more) => box(at, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [size, size, size], size, color, more);

  const spine = less(p.neck, p.hips), chest = frame(less(p.shoulder.left, p.shoulder.right), less(p.neck, p.waist)), pelvis = frame(less(p.hip.left, p.hip.right), less(p.waist, p.hips));
  const tall = Math.hypot(...spine), wide = Math.hypot(...less(p.shoulder.left, p.shoulder.right));
  limb(p.hips, between(p.waist, p.neck, .4), .1, .115, DARK, {squash: [1, 1, .75]});
  box(add(p.hips, pelvis[1], .015), pelvis, [.15, .085, .105], .065, SHELL, {taper: [.7, 1]});
  const middle = add(between(p.waist, p.neck, .6), chest[2], .005);
  box(middle, chest, [wide * .46, tall * .31, .125], .08, SHELL, {taper: [.66, 1]});
  box(add(add(middle, chest[2], .108), chest[1], tall * .1), chest, [.05, .018, .022], .012, DARK);
  const face = frame(less(p.eye.left, p.eye.right), [0, 1, 0]);
  face[2] = unit(p.gaze); face[0] = unit(less(less(p.eye.left, p.eye.right), face[2].map(v => v * dot(face[2], less(p.eye.left, p.eye.right))))); face[1] = cross(face[2], face[0]);
  const skull = add(p.skull, face[2], -.085);
  limb(between(p.waist, p.neck, .9), add(skull, face[1], -.05), .056, .05, DARK);
  box(add(skull, face[1], .012), face, [.088, .112, .105], .078, SHELL, {taper: [.7, 1]});
  box(add(skull, face[2], .055), face, [.074, .05, .058], .042, VISOR, {gloss: .9});
  for (const s of [-1, 1]) {
    box(add(add(skull, face[2], .109), face[0], s * .032), face, [.013, .017, .006], .006, EYE, {glow: 1});
    box(add(skull, face[0], s * .088), face, [.014, .034, .034], .013, DARK);
  }

  for (const s of ['left', 'right']) {
    const color = side[s], [shoulder, elbow, wrist, hip, knee, ankle] = ['shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle'].map(name => p[name][s]);
    ball(shoulder, .068, color);
    cut(shoulder, elbow, .2, .84, .05, .043, SHELL);
    cut(shoulder, elbow, 0, 1, .032, .032, DARK);
    ball(elbow, .046, color);
    cut(elbow, wrist, .2, .82, .047, .034, SHELL);
    cut(elbow, wrist, 0, 1, .025, .025, DARK);
    ball(hip, .075, DARK);
    cut(hip, knee, .16, .84, .08, .058, SHELL);
    cut(hip, knee, 0, 1, .04, .04, DARK);
    ball(knee, .06, color);
    cut(knee, ankle, .16, .84, .059, .04, SHELL);
    cut(knee, ankle, 0, 1, .03, .03, DARK);
    ball(ankle, .042, DARK);
    const sole = less(p.toe[s], p.heel[s]), length = Math.hypot(...sole), foot = frame(cross(less(knee, ankle), sole), less(knee, ankle));
    foot[2] = unit(sole); foot[0] = unit(cross(foot[1], foot[2])); foot[1] = cross(foot[2], foot[0]);
    const under = between(p.heel[s], p.toe[s], .54);
    box(add(under, foot[1], .012), foot, [.046, .018, length / 2 + .035], .017, color);
    box(add(add(under, foot[1], .042), foot[2], -.012), foot, [.042, .03, length / 2 + .01], .028, SHELL);

    const {across, along, fingers} = p.hand[s], hand = frame(across, along), knuckles = fingers.slice(1).map(f => f[0]);
    const end = knuckles.reduce((sum, k) => add(sum, k, 1 / knuckles.length), [0, 0, 0]), first = list.length;
    box(between(wrist, end, .52), hand, [.04, Math.hypot(...less(end, wrist)) * .46, .017], .015, SHELL, {taper: [.72, 1]});
    ball(wrist, .03, DARK);
    for (const finger of fingers) for (let i = 1; i < finger.length; i++) limb(finger[i - 1], finger[i], .0105, .0095, SHELL);
    list.slice(first).forEach(part => { part.hand = s; });
  }
  return list;
}

const paint = document.createElement('canvas').getContext('2d'), known = {};
/** A CSS color as three numbers up to 1. */
const rgb = text => known[text] ??= (paint.fillStyle = text.trim(), [1, 3, 5].map(i => parseInt(paint.fillStyle.slice(i, i + 2), 16) / 255));

export class Robot {
  constructor(canvas) {
    const g = canvas.getContext('webgl2', {antialias: true, stencil: true}), [vertices, faces] = sphere();
    const program = (...sources) => {
      const made = g.createProgram(), at = {};
      sources.forEach((source, i) => {
        const shader = g.createShader(i ? g.FRAGMENT_SHADER : g.VERTEX_SHADER);
        g.shaderSource(shader, source);
        g.compileShader(shader);
        g.attachShader(made, shader);
      });
      g.bindAttribLocation(made, 0, sources[0] === VERTEX ? 'dir' : 'at');
      g.linkProgram(made);
      if (!g.getProgramParameter(made, g.LINK_STATUS)) throw Error(g.getProgramInfoLog(made));
      for (let i = g.getProgramParameter(made, g.ACTIVE_UNIFORMS) - 1; i >= 0; i--) { const {name} = g.getActiveUniform(made, i); at[name] = g.getUniformLocation(made, name); }
      return {made, at};
    };
    const array = (data, length, elements) => {
      const made = g.createVertexArray();
      g.bindVertexArray(made);
      g.bindBuffer(g.ARRAY_BUFFER, g.createBuffer());
      g.bufferData(g.ARRAY_BUFFER, data, g.STATIC_DRAW);
      g.enableVertexAttribArray(0);
      g.vertexAttribPointer(0, length, g.FLOAT, false, 0, 0);
      if (elements) { g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ELEMENT_ARRAY_BUFFER, elements, g.STATIC_DRAW); }
      return made;
    };
    Object.assign(this, {canvas, g, count: faces.length, body: program(VERTEX, FRAGMENT), floor: program(FLOOR_VERTEX, FLOOR_FRAGMENT),
      ball: array(vertices, 3, faces), square: array(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), 2)});
    g.enable(g.BLEND);
    g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA);
  }

  /** pose: see parts(), or null for the floor alone. The camera looks at `target` from the angles yaw and pitch and sees `half` metres
   *  above and below it; the floor is a disc of `reach` metres around [target x, ground, target z]. `hands` is the side in CSS pixels of a
   *  picture of each hand in the lower corners, or 0. */
  draw(pose, {yaw, pitch, target, half, ground, reach, hands = 0}) {
    const {canvas, g} = this, density = devicePixelRatio || 1, w = Math.round(canvas.clientWidth * density), h = Math.round(canvas.clientHeight * density);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, {width: w, height: h});
    const css = getComputedStyle(canvas), color = name => rgb(css.getPropertyValue(`--robot-${name}`));
    g.clearColor(0, 0, 0, 0);
    g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT | g.STENCIL_BUFFER_BIT);
    const camera = this.camera(yaw, pitch, target, half, w / h), list = pose ? parts(pose, {left: color('left'), right: color('right')}) : [];
    g.viewport(0, 0, w, h);
    g.disable(g.DEPTH_TEST);
    const {made, at} = this.floor;
    g.useProgram(made);
    g.uniformMatrix4fv(at.view, false, camera.view);
    g.uniform3fv(at.middle, [target[0], ground, target[2]]);
    g.uniform1f(at.reach, reach);
    g.uniform3fv(at.floorColor, color('floor'));
    g.uniform3fv(at.gridColor, color('grid'));
    g.bindVertexArray(this.square);
    g.drawArrays(g.TRIANGLE_STRIP, 0, 4);
    // Each point of the shadow is darkened once, however many parts are above it.
    g.enable(g.STENCIL_TEST);
    g.stencilFunc(g.EQUAL, 0, 255);
    g.stencilOp(g.KEEP, g.KEEP, g.INCR);
    this.put(list, camera, .4, ground);
    g.disable(g.STENCIL_TEST);
    g.enable(g.DEPTH_TEST);
    this.put(list, camera, 0, ground);
    const size = Math.round(hands * density);
    if (size && pose) for (const [s, x] of [['right', 0], ['left', w - size]]) {
      const own = list.filter(part => part.hand === s);
      g.viewport(x, 0, size, size);
      g.enable(g.SCISSOR_TEST);
      g.scissor(x, 0, size, size);
      g.clear(g.DEPTH_BUFFER_BIT);
      this.put(own, this.camera(yaw, pitch, own[0].centre, .15, 1), 0, ground);
      g.disable(g.SCISSOR_TEST);
    }
  }

  camera(yaw, pitch, target, half, aspect) {
    const distance = half * 5, back = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)], x = [Math.cos(yaw), 0, -Math.sin(yaw)], y = cross(back, x);
    const eye = add(target, back, distance), near = distance * .05, far = distance * 4, f = distance / half, depth = (far + near) / (near - far);
    const row = (v, k) => [...v.map(c => c * k), -dot(v, eye) * k], [a, b, c] = [row(x, f / aspect), row(y, f), row(back, 1)];
    return {eye, view: [0, 1, 2, 3].flatMap(i => [a[i], b[i], c[i] * depth + (i === 3 ? 2 * far * near / (near - far) : 0), -c[i]])};
  }

  put(list, {eye, view}, shadow, ground) {
    const {g, body: {made, at}} = this;
    g.useProgram(made);
    g.bindVertexArray(this.ball);
    g.uniformMatrix4fv(at.view, false, view);
    g.uniform3fv(at.eye, eye);
    g.uniform3fv(at.light, LIGHT);
    g.uniform1f(at.shadow, shadow);
    g.uniform1f(at.ground, ground);
    for (const {centre, axes, core, radius, color, squash = [1, 1, 1], taper = [1, 1], gloss = .25, glow = 0} of list) {
      g.uniform3fv(at.centre, centre);
      g.uniformMatrix3fv(at.axes, false, axes.flat());
      g.uniform3fv(at.core, core);
      g.uniform3fv(at.squash, squash);
      g.uniform2fv(at.radius, radius);
      g.uniform2fv(at.taper, taper);
      g.uniform3fv(at.color, color);
      g.uniform1f(at.gloss, gloss);
      g.uniform1f(at.glow, glow);
      g.drawElements(g.TRIANGLES, this.count, g.UNSIGNED_SHORT, 0);
    }
  }
}
