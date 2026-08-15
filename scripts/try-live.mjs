// Open a visible Chrome for Testing window with Sero loaded, land on an
// AI-image feed, and keep the browser open for manual browsing.
import { join, resolve, dirname } from 'node:path';
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
function findCFT() {
  for (const cache of [join(root, 'chrome'), join(homedir(), '.cache', 'puppeteer', 'chrome')]) {
    if (!existsSync(cache)) continue;
    for (const build of readdirSync(cache).sort().reverse()) {
      const exe = join(cache, build, 'chrome-win64', 'chrome.exe');
      if (existsSync(exe)) return exe;
    }
  }
  return null;
}

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || findCFT(),
  headless: false,
  defaultViewport: null,
  args: [
    `--disable-extensions-except=${join(root, 'extension')}`,
    `--load-extension=${join(root, 'extension')}`,
    '--no-first-run',
    '--start-maximized',
    '--hide-crash-restore-bubble'
  ]
});

// close the auto-opened setup tab once the engine is warm
const offTarget = await browser.waitForTarget((t) => t.url().endsWith('offscreen.html'), { timeout: 30000 });
const s = await offTarget.createCDPSession();
for (let i = 0; i < 60; i++) {
  const r = await s.send('Runtime.evaluate', {
    expression: 'typeof __sero === "object" && __sero.Engine.models.length >= 2', returnByValue: true
  });
  if (r.result.value === true) break;
  await new Promise((r2) => setTimeout(r2, 1000));
}
for (const t of browser.targets()) {
  if (t.type() === 'page' && t.url().includes('setup.html')) (await t.page())?.close().catch(() => {});
}

const page = await browser.newPage();
await page.goto('https://openart.ai/discovery', { waitUntil: 'domcontentloaded', timeout: 60000 }).catch(() => {});
console.log('Sero is live — browse anywhere. Close the Chrome window to end.');
browser.on('disconnected', () => process.exit(0));
