// Headless Chromium with WebGPU on the real GPU, plus the static server.
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { serve } from './serve.mjs';

function findChromium() {
  if (process.env.CHROME) return process.env.CHROME;
  if (process.platform === 'darwin') {
    const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
    if (fs.existsSync(chrome)) return chrome;
  }
  const dir = path.join(os.homedir(), '.cache/ms-playwright');
  const builds = fs.readdirSync(dir).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.split('-')[1]) - Number(a.split('-')[1]));
  for (const b of builds) {
    const exe = path.join(dir, b, 'chrome-linux64/chrome');
    if (fs.existsSync(exe)) return exe;
  }
  throw new Error('No Chromium found. Run: npx playwright install chromium');
}

export async function open(urlPath = '/tools/blank.html', { width = 1280, height = 720, port = 8123 } = {}) {
  const server = await serve(port);
  const browser = await chromium.launch({
    executablePath: findChromium(), headless: true,
    args: process.platform === 'darwin' ? ['--enable-unsafe-webgpu'] : ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-webgpu-developer-features'],
  });
  const page = await browser.newPage({ viewport: { width, height } });
  let logged = 0;
  page.on('console', (m) => { if (logged++ < 12) console.log('[page]', m.text().slice(0, 1500)); });
  page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  await page.goto(`http://localhost:${port}${urlPath}`);
  const close = async () => { await browser.close(); server.close(); };
  return { page, close };
}
