import {FPS, fromNpz, fromRecording, toBvh} from './motion.js';
import {draw, framed} from './stage.js';
import {TEXT} from './text.js';

const $ = id => document.getElementById(id);
const ENCODERS = ['multilingual', 'translating'];
const NAMES = {kimodo: 'Kimodo', ardy: 'ARDY'};
const HOLD = 12; // frames the last pose stays before the motion starts again
const state = {
  ui: navigator.language.startsWith('zh') ? 'zh' : 'en', sentence: 0, spoken: 'zh', model: 'kimodo', status: null, busy: false,
  time: 0, yaw: .5, playing: !matchMedia('(prefers-reduced-motion: reduce)').matches,
};
// What each side shows: a motion with what was said, or a note (a function of the texts) in its place.
const sides = Object.fromEntries(ENCODERS.map(e => [e, {figure: document.querySelector(`[data-encoder=${e}]`), clip: null, note: null}]));
const recordings = {};
let index, skeleton, asked = 0, filled = ''; // the prompt that showRecording() put in the box

const t = () => TEXT[state.ui];
const live = () => Boolean(state.status && Object.values(state.status.models).some(Boolean) && Object.values(state.status.encoders).some(Boolean));
// Without the comparison one side is left: the new encoder, or the only one that can generate.
const shown = () => $('compare').checked ? ENCODERS : [live() && !state.status.encoders.multilingual ? 'translating' : 'multilingual'];
const frames = () => Math.max(1, ...shown().map(e => sides[e].clip?.motion.frames ?? 1));
const json = async url => {
  const answer = await fetch(url);
  if (!answer.ok) throw Error(`${url}: ${answer.status}`);
  return answer.json();
};

function segment(id, get, set) {
  const mark = () => { for (const b of $(id).children) b.setAttribute('aria-pressed', b.dataset.value === get()); };
  $(id).addEventListener('click', e => {
    const button = e.target.closest('button');
    if (button) { set(button.dataset.value); mark(); }
  });
  mark();
}

function mode() {
  const s = state.status, x = t(), say = [];
  if (s === undefined) say.push(x.examples, x.offline);
  else if (s === null) say.push(x.checking);
  else if (live()) say.push(x.live);
  else if (s.error) say.push(x.examples);
  else say.push(x.examples, s.supported ? x.missing : x.unsupported);
  if (s && !s.error && live() && !s.models[state.model]) say.push(x.noModel(NAMES[state.model]));
  $('mode').innerHTML = say.join(' ');
  if (s?.error) $('mode').append(' ' + x.unreachable(s.error)); // plain text: it comes from outside
}

/** Puts state into words and controls; the pictures are drawn by the loop. */
function render() {
  const x = t();
  document.documentElement.lang = state.ui;
  document.documentElement.classList.toggle('live', live());
  document.title = x.title;
  mode();
  [...$('sentence').options].forEach((o, i) => {
    const s = index.sentences[i];
    o.textContent = s[state.spoken] + (s.weak ? ` (${x.weak[s.weak]})` : '');
  });
  $('sentence').lang = state.spoken;
  $('seconds-text').textContent = x.seconds($('seconds').value);
  $('generate').textContent = state.busy ? x.generating : x.generate;
  $('generate').disabled = state.busy || !live() || !state.status.models[state.model] || !shown().some(e => state.status.encoders[e]);
  $('fields').disabled = state.busy;
  $('play').textContent = state.playing ? x.pause : x.play;
  $('time').setAttribute('aria-label', x.time);
  $('stages').classList.toggle('two', shown().length > 1);
  for (const e of ENCODERS) {
    const {figure, clip, note} = sides[e];
    figure.hidden = !shown().includes(e);
    figure.querySelector('.about').textContent = clip && !note ? clip.about(x) : '';
    figure.querySelector('.note').textContent = note ? note(x) : '';
    figure.querySelector('canvas').setAttribute('aria-label', x.picture(x.side[e], clip?.said ?? ''));
    const save = figure.querySelector('.save');
    save.replaceChildren(...(clip && !note ? ['bvh', ...(clip.npz ? ['npz'] : [])] : []).map(kind => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = x[kind];
      button.onclick = () => download(clip, e, kind);
      return button;
    }));
  }
}

function download(clip, encoder, kind) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(kind === 'npz' ? new Blob([clip.npz]) : new Blob([toBvh(clip.motion, skeleton)], {type: 'text/plain'}));
  link.download = `${clip.said.replace(/[\s\\/:*?"<>|.,，。、]+/g, '-').slice(0, 40)}-${clip.model}-${encoder}.${kind}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

async function showRecording() {
  const mine = ++asked, {model, sentence, spoken} = state, name = `examples/${model}-${sentence}.json`, said = index.sentences[sentence][spoken];
  $('prompt').value = filled = said;
  $('prompt').lang = spoken;
  try {
    const clips = await (recordings[name] ??= json(name));
    if (mine !== asked) return;
    for (const e of ENCODERS) Object.assign(sides[e], {note: null, clip: {motion: framed(fromRecording(clips[`${e}/${spoken}`])), said, model, about: x => `${NAMES[model]} · ${x.recorded}`}});
    state.time = 0;
  } catch (error) {
    console.error(error);
    delete recordings[name];
    if (mine !== asked) return;
    for (const e of ENCODERS) Object.assign(sides[e], {clip: null, note: x => x.unread});
  }
  render();
}

const post = (path, body) => fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});

/** Waits until model runs with encoder, telling on that side how far it is. */
async function ready(model, encoder) {
  const from = Date.now();
  for (;;) {
    const status = await json('api/status'), service = status.services[`${model}/${encoder}`];
    if (!service) throw status.error ? Error(status.error) : 'stopped';
    const {state: now, error} = service;
    if (now === 'ready') return;
    if (now === 'failed') throw Error(error);
    const seconds = Math.round((Date.now() - from) / 1000);
    sides[encoder].note = x => x[now](seconds);
    render();
    await new Promise(done => setTimeout(done, 700));
  }
}

async function generate(encoder, model, prompt, seconds, seed) {
  await ready(model, encoder);
  sides[encoder].note = x => x.computing;
  render();
  const answer = await post('api/generate', {model, encoder, prompt, seconds, seed});
  if (answer.status === 503) throw 'busy';
  if (answer.status === 504) throw 'slow';
  if (!answer.ok) throw Error((await answer.json()).error);
  const npz = await answer.arrayBuffer(), ms = +answer.headers.get('X-Generate-Ms') + +answer.headers.get('X-Encode-Ms');
  Object.assign(sides[encoder], {note: null, clip: {motion: framed(fromNpz(npz)), npz, said: prompt, model, about: x => `${NAMES[model]} · ${x.made(ms)}`}});
  state.time = 0;
  state.playing = true;
}

$('controls').addEventListener('submit', async event => {
  event.preventDefault();
  if (!live() || state.busy) return;
  if (!$('prompt').value.trim()) return $('prompt').focus();
  asked++; // a recording still on its way must not replace what is made now
  state.busy = true;
  const {model} = state, prompt = $('prompt').value.trim(), seconds = +$('seconds').value, seed = +$('seed').value;
  const usable = shown().filter(e => state.status.encoders[e]);
  for (const e of ENCODERS) Object.assign(sides[e], {clip: null, note: usable.includes(e) ? x => x.waiting : x => state.status.encoders[e] ? x.notAsked : x.noEncoder[e]});
  render();
  const failed = (e, error) => {
    console.error(error);
    sides[e].note = x => typeof error === 'string' ? x[error] : error instanceof TypeError ? x.gone : x.failed(error.message);
  };
  try {
    for (const encoder of usable) {
      const answer = await post('api/start', {model, encoder});
      if (!answer.ok) throw Error((await answer.json()).error);
    }
    for (const e of usable) { // one after the other: both use the same graphics chip
      try { await generate(e, model, prompt, seconds, seed); } catch (error) { failed(e, error); }
      render();
    }
  } catch (error) {
    usable.forEach(e => failed(e, error));
  }
  state.busy = false;
  render();
});

let last = 0;
function loop(now) {
  const passed = Math.min(.1, (now - last) / 1000), all = frames();
  last = now;
  if (state.playing) {
    state.time += passed * FPS;
    if (state.time > all - 1 + HOLD) state.time = 0;
  }
  const time = Math.min(state.time, all - 1), clips = shown().map(e => sides[e].clip?.motion).filter(Boolean);
  const box = {reach: Math.max(.6, ...clips.map(c => c.reach)), top: Math.max(1.8, ...clips.map(c => c.top))};
  for (const e of shown()) draw(sides[e].figure.querySelector('canvas'), skeleton.names, sides[e].clip?.motion, time, state.yaw, box);
  $('time').max = all - 1;
  $('time').value = time;
  $('clock').textContent = t().clock(time / FPS, all / FPS);
  requestAnimationFrame(loop);
}

$('play').onclick = () => {
  state.playing = !state.playing;
  if (state.playing && state.time >= frames() - 1) state.time = 0;
  render();
};
$('time').oninput = () => {
  state.playing = false;
  state.time = +$('time').value;
  render();
};
for (const e of ENCODERS) {
  const canvas = sides[e].figure.querySelector('canvas');
  let from = null;
  canvas.onpointerdown = event => { from = event.clientX; canvas.setPointerCapture(event.pointerId); };
  canvas.onpointermove = event => { if (from !== null) { state.yaw += (event.clientX - from) * .01; from = event.clientX; } };
  canvas.onpointerup = canvas.onpointercancel = () => { from = null; };
  canvas.onkeydown = event => {
    const step = {ArrowLeft: -.2, ArrowRight: .2}[event.key];
    if (step) { state.yaw += step; event.preventDefault(); }
  };
}
$('sentence').onchange = () => { state.sentence = +$('sentence').value; showRecording(); };
/** After another language or model is chosen: its recording, unless the user has written a sentence of their own. */
const chosen = () => live() && $('prompt').value !== filled ? render() : showRecording();
$('compare').onchange = render;
$('seconds').oninput = render;
$('reseed').onclick = () => { $('seed').value = Math.floor(Math.random() * 2 ** 32); };

[index, skeleton] = await Promise.all([json('examples/index.json'), json('examples/skeleton.json')]);
index.sentences.forEach((_, i) => $('sentence').add(new Option('', i)));
state.spoken = state.ui;
segment('ui-language', () => state.ui, v => { state.ui = v; render(); });
segment('spoken', () => state.spoken, v => { state.spoken = v; chosen(); });
segment('model', () => state.model, v => { state.model = v; chosen(); });
await showRecording();
requestAnimationFrame(loop);
state.status = await json('api/status').catch(() => undefined);
if (live()) $('compare').checked = ENCODERS.every(e => state.status.encoders[e]);
if (live() && !state.status.models[state.model]) document.querySelector(`#model [data-value=${Object.keys(NAMES).find(m => state.status.models[m])}]`).click();
render();
