// usage: node record_media.mjs CHROMIUM OUT_DIR [three|page|check]     (demo.py running; page and check with everything installed)
// Films the real page in a headless browser of its own and makes the GIFs and pictures of docs/media with ffmpeg, at real speed.
//   three  three-languages.gif: web/three.html once through
//   page   page-zh.gif, page-en.gif and one picture each: type a sentence, generate, watch. The models are loaded beforehand
//   check  a motion in each language is generated, played and downloaded; pictures at 1280 and 390 px. OUT_DIR gets them and the files
import {execFileSync, spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';

const URL_ = 'http://127.0.0.1:48931/';
const FILMED = {zh: '一个人往前走，弯腰捡起地上的东西', en: 'A person walks forward, bends down and picks something up from the floor.'};
const [chromium, target, what = 'three'] = process.argv.slice(2), out = resolve(target), pause = ms => new Promise(done => setTimeout(done, ms));
mkdirSync(out, {recursive: true});
const scratch = mkdtempSync(join(tmpdir(), 'record-media-'));
const browser = spawn(chromium, ['--headless', '--use-angle=metal', '--remote-debugging-port=0', `--user-data-dir=${scratch}/profile`, '--hide-scrollbars', 'about:blank'], {stdio: ['ignore', 'ignore', 'pipe']});
const address = await new Promise(found => { let said = ''; browser.stderr.on('data', d => { const m = (said += d).match(/ws:\/\/\S+/); if (m) found(m[0]); }); });
const targets = await (await fetch(`http://${new URL(address).host}/json`)).json();
const socket = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
await new Promise(open => { socket.onopen = open; });
const waiting = new Map();
let calls = 0, frames = null;
socket.onmessage = ({data}) => {
  const m = JSON.parse(data);
  if (m.id) { const [done, fail] = waiting.get(m.id); waiting.delete(m.id); m.error ? fail(Error(m.error.message)) : done(m.result); }
  else if (m.method === 'Page.screencastFrame') {
    frames?.push([m.params.metadata.timestamp, m.params.data]);
    send('Page.screencastFrameAck', {sessionId: m.params.sessionId});
  }
};
const send = (method, params = {}) => new Promise((done, fail) => { waiting.set(++calls, [done, fail]); socket.send(JSON.stringify({id: calls, method, params})); });
const run = async code => {
  const {result, exceptionDetails} = await send('Runtime.evaluate', {expression: code, awaitPromise: true, returnByValue: true});
  if (exceptionDetails) throw Error(exceptionDetails.exception.description);
  return result.value;
};
const until = async (code, seconds) => { for (let i = 0; i < seconds * 10; i++) { if (await run(code)) return; await pause(100); } throw Error(`still not: ${code}`); };
const size = (width, height) => send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
const open = async path => { await send('Page.navigate', {url: URL_ + path}); await pause(300); };
const choose = (id, value) => run(`document.querySelector('#${id} [data-value=${value}]').click()`);
const picture = async name => writeFileSync(join(out, name), Buffer.from((await send('Page.captureScreenshot', {format: 'jpeg', quality: 88})).data, 'base64'));

async function film(name, action) {
  frames = [];
  await send('Page.startScreencast', {format: 'png'});
  await action();
  await send('Page.stopScreencast');
  const shots = frames, list = ['ffconcat version 1.0'];
  frames = null;
  shots.forEach(([at, data], i) => {
    writeFileSync(join(scratch, `${name}-${i}.png`), Buffer.from(data, 'base64'));
    list.push(`file ${name}-${i}.png`, `duration ${Math.max(.001, (shots[i + 1]?.[0] ?? at + .05) - at).toFixed(4)}`);
  });
  writeFileSync(join(scratch, `${name}.txt`), list.join('\n'));
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-f', 'concat', '-i', join(scratch, `${name}.txt`), '-vf',
    'fps=15,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle', '-loop', '0', join(out, `${name}.gif`)]);
  console.log(name, shots.length, 'frames in', (shots.at(-1)[0] - shots[0][0]).toFixed(1), 's');
}

const generate = async seconds => { await run(`document.querySelector('#generate').click()`); await until(`!document.querySelector('#fields').disabled`, seconds); };
const work = {
  async three() {
    await size(1000, 440);
    await open('three.html?model=kimodo&sentences=1,2,4');
    await until(`document.documentElement.dataset.turn === '2'`, 20);
    await until(`document.documentElement.dataset.turn === '0'`, 20);
    await film('three-languages', async () => { await until(`document.documentElement.dataset.turn === '2'`, 20); await until(`document.documentElement.dataset.turn === '0'`, 20); });
  },
  async page() {
    await size(1120, 740);
    await open('');
    for (const lang of ['zh', 'en']) {
      await until(`document.documentElement.classList.contains('live')`, 20);
      await choose('ui-language', lang);
      await choose('spoken', lang);
      await generate(300); // loads the models; not filmed
      await run(`document.querySelector('#prompt').value = ''; document.querySelector('#prompt').focus()`);
      await film(`page-${lang}`, async () => {
        const text = FILMED[lang], step = lang === 'zh' ? 1 : 4;
        for (let i = 0; i < text.length; i += step) { await send('Input.insertText', {text: text.slice(i, i + step)}); await pause(110); }
        await pause(500);
        await generate(60);
        await pause(4300);
      });
      await pause(1500);
      await picture(`page-${lang}.jpg`);
    }
  },
  async check() {
    await send('Browser.setDownloadBehavior', {behavior: 'allow', downloadPath: out});
    await size(1280, 800);
    await open('');
    await until(`document.documentElement.classList.contains('live')`, 20);
    await choose('ui-language', 'zh');
    for (const model of ['kimodo', 'ardy']) for (const lang of ['zh', 'ja', 'en']) {
      await choose('model', model);
      await choose('spoken', lang);
      await generate(300);
      const told = await run(`[...document.querySelectorAll('.about, .note')].map(e => e.textContent).filter(Boolean).join(' | ')`);
      const before = await run(`+document.querySelector('#time').value`);
      await pause(500);
      console.log(model, lang, await run(`document.querySelector('#prompt').value`), '|', told, '| playing:', await run(`+document.querySelector('#time').value`) !== before);
      const saved = readdirSync(out).length;
      await run(`document.querySelectorAll('[data-encoder=multilingual] .save button').forEach(b => b.click())`);
      for (let i = 0; i < 50 && readdirSync(out).filter(f => !f.endsWith('.crdownload')).length < saved + 2; i++) await pause(100);
    }
    await picture('wide.jpg');
    await size(390, 844);
    await pause(500);
    await picture('narrow.jpg');
    console.log('width at 390 px:', await run('document.documentElement.scrollWidth'), readdirSync(out).join(' '));
  },
};
await send('Page.enable');
try { await work[what](); } finally { browser.kill(); await pause(300); rmSync(scratch, {recursive: true, force: true}); }
process.exit(0);
