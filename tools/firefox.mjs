// Load the page in the installed Firefox with WebGPU switched on, print its
// console output and save a screenshot. Uses WebDriver BiDi directly.
// usage: node tools/firefox.mjs [--q=low --wait=6000 --name=firefox]
// --display=NAME runs a visible window on that Wayland display instead of
// headless Firefox, whose document is hidden and gets no animation frames.
// A compositor without a screen works:
//   mutter --headless --virtual-monitor 2880x1920@120 --wayland-display wayland-nv --no-x11
// --dpr=2 sets the device pixel ratio, --query=a=1&b=2 sets the URL options.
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
  'user_pref("browser.aboutwelcome.enabled", false);',
  'user_pref("browser.startup.page", 0);',
  'user_pref("browser.startup.homepage", "about:blank");',
  'user_pref("startup.homepage_welcome_url", "");',
  'user_pref("startup.homepage_welcome_url.additional", "");',
  'user_pref("startup.homepage_override_url", "");',
  'user_pref("browser.startup.homepage_override.mstone", "ignore");',
  ...(flags.dpr ? [`user_pref("layout.css.devPixelsPerPx", "${flags.dpr}");`] : []),
].join('\n'));
const shown = flags.display ? { env: { ...process.env, WAYLAND_DISPLAY: flags.display, MOZ_ENABLE_WAYLAND: '1', DISPLAY: '' } } : {};
const ff = spawn(process.env.FIREFOX || 'firefox', [...(flags.display ? [] : ['--headless']), '--no-remote', '--profile', profile, `--remote-debugging-port=${dbg}`, `--width=${flags.width || 1280}`, `--height=${flags.height || 720}`], { stdio: 'ignore', ...shown });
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
  else if (m.method === 'log.entryAdded' && !/fedoraproject|cloudflareinsights|NUXT/.test(String(m.params.text))) console.log(`[${m.params.level}]`, String(m.params.text).slice(0, 1200));
};
const send = (method, params = {}) => new Promise((res) => { const n = ++id; pending.set(n, res); ws.send(JSON.stringify({ id: n, method, params })); });
await send('session.new', { capabilities: {} });
await send('session.subscribe', { events: ['log.entryAdded'] });
const tree = await send('browsingContext.getTree');
let context = tree.result.contexts[0].context;
if (flags.display) {
  // A new foreground tab; the distribution's start page stays in the first one.
  const made = await send('browsingContext.create', { type: 'tab', background: false });
  for (const c of tree.result.contexts) await send('browsingContext.close', { context: c.context });
  context = made.result.context;
  await send('browsingContext.activate', { context });
}
await send('browsingContext.navigate', { context, url: `http://localhost:${port}/index.html${flags.query ? '?' + flags.query : flags.q ? '?q=' + flags.q : ''}`, wait: 'complete' });
if (flags.display) {
  // An extension's welcome page can open after ours and take the foreground,
  // which hides our tab: close what else has opened and come forward again.
  for (let k = 0; k < 2; k++) {
    await sleep(1500);
    const now = await send('browsingContext.getTree');
    for (const c of now.result.contexts) if (c.context !== context) await send('browsingContext.close', { context: c.context });
    await send('browsingContext.activate', { context });
  }
}
await sleep(Number(flags.wait || 6000));
const ev = await send('script.evaluate', { expression: `JSON.stringify({ gpu: !!navigator.gpu, app: !!window.app, quality: window.app && window.app.quality, nSteps: window.app && window.app.nSteps, stepMs: window.app && window.app.stepMs, hud: document.getElementById('stat').textContent, canvas: [document.getElementById('c').width, document.getElementById('c').height], dpr: devicePixelRatio, hz: window.app && window.app.hz, hidden: document.hidden, msg: document.getElementById('msg').textContent })`, target: { context }, awaitPromise: false });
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
