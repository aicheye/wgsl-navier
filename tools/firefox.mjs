// Load the page in the installed Firefox with WebGPU switched on, print its
// console output and save a screenshot. Uses WebDriver BiDi directly.
// usage: node tools/firefox.mjs [--q=low --wait=6000 --name=firefox]
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { serve } from './serve.mjs';

const flags = Object.fromEntries(process.argv.slice(2).filter((a) => a.startsWith('--')).map((a) => { const i = a.indexOf('='); return i < 0 ? [a.slice(2), '1'] : [a.slice(2, i), a.slice(i + 1)]; }));
const port = 8124, dbg = 9333;
const server = await serve(port);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'ff-webgpu-'));
fs.writeFileSync(path.join(profile, 'user.js'), [
  'user_pref("dom.webgpu.enabled", true);',
  'user_pref("gfx.webgpu.ignore-blocklist", true);',
  'user_pref("browser.shell.checkDefaultBrowser", false);',
  'user_pref("datareporting.policy.dataSubmissionEnabled", false);',
].join('\n'));
const ff = spawn(process.env.FIREFOX || 'firefox', ['--headless', '--no-remote', '--profile', profile, `--remote-debugging-port=${dbg}`, '--width=1280', '--height=720'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws;
for (let i = 0; i < 40 && !ws; i++) {
  await sleep(500);
  ws = await new Promise((res) => { const s = new WebSocket(`ws://127.0.0.1:${dbg}/session`); s.onopen = () => res(s); s.onerror = () => res(null); });
}
if (!ws) { console.log('could not connect to Firefox'); ff.kill(); server.close(); process.exit(1); }
let id = 0; const pending = new Map();
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  else if (m.method === 'log.entryAdded') console.log(`[${m.params.level}]`, String(m.params.text).slice(0, 1200));
};
const send = (method, params = {}) => new Promise((res) => { const n = ++id; pending.set(n, res); ws.send(JSON.stringify({ id: n, method, params })); });
await send('session.new', { capabilities: {} });
await send('session.subscribe', { events: ['log.entryAdded'] });
const tree = await send('browsingContext.getTree');
const context = tree.result.contexts[0].context;
await send('browsingContext.navigate', { context, url: `http://localhost:${port}/index.html${flags.q ? '?q=' + flags.q : ''}`, wait: 'complete' });
await sleep(Number(flags.wait || 6000));
const ev = await send('script.evaluate', { expression: `JSON.stringify({ gpu: !!navigator.gpu, app: !!window.app, quality: window.app && window.app.quality, nSteps: window.app && window.app.nSteps, stepMs: window.app && window.app.stepMs, hud: document.getElementById('hud').textContent, msg: document.getElementById('msg').textContent })`, target: { context }, awaitPromise: false });
console.log('page:', ev.result?.result?.value ?? JSON.stringify(ev));
const info = await send('script.evaluate', { expression: `navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).then((a) => JSON.stringify({ vendor: a.info.vendor, architecture: a.info.architecture, device: a.info.device, description: a.info.description, fallback: a.info.isFallbackAdapter }))`, target: { context }, awaitPromise: true });
console.log('adapter:', info.result?.result?.value ?? JSON.stringify(info).slice(0, 300));
if (flags.eval) {
  // --eval=file.js: run the file's expression in the page and print its result.
  const r = await send('script.evaluate', { expression: fs.readFileSync(flags.eval, 'utf8'), target: { context }, awaitPromise: true });
  console.log('eval:', r.result?.result?.value ?? JSON.stringify(r).slice(0, 1500));
}
const shot = await send('browsingContext.captureScreenshot', { context });
if (shot.result?.data) fs.writeFileSync(`tools/out/${flags.name || 'firefox'}.png`, Buffer.from(shot.result.data, 'base64'));
ws.close(); ff.kill(); server.close();
await sleep(300);
fs.rmSync(profile, { recursive: true, force: true });
process.exit(0);
