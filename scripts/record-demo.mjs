// Records a demo video of Sero running live: AI images on lexica.art get
// flagged/blurred, real photos on Wikimedia Commons get green "Real" badges.
// Captures a JPEG frame stream (robust across navigations), then assembles
// demo.mp4 with ffmpeg.
import { join, resolve, dirname } from 'node:path';
import { existsSync, readdirSync, mkdirSync, rmSync } from 'node:fs';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import puppeteer from 'puppeteer-core';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const framesDir = join(root, 'demo-frames');
rmSync(framesDir, { recursive: true, force: true });
mkdirSync(framesDir);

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
const CHROME = process.env.CHROME_PATH || findCFT();
if (!CHROME) throw new Error('Chrome for Testing not found; set CHROME_PATH');

const extPath = join(root, 'extension');
const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: false,
  defaultViewport: { width: 1280, height: 800 },
  args: [
    `--disable-extensions-except=${extPath}`,
    `--load-extension=${extPath}`,
    '--no-first-run',
    '--window-size=1300,900',
    '--hide-crash-restore-bubble'
  ]
});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- frame capture loop (~8 fps best effort) ----
let frameNo = 0;
let capturing = false;
let capturePage = null;
async function captureLoop() {
  while (capturing) {
    const t0 = Date.now();
    try {
      await capturePage.screenshot({
        path: join(framesDir, `f${String(frameNo).padStart(5, '0')}.jpg`),
        type: 'jpeg', quality: 82
      });
      frameNo++;
    } catch { /* mid-navigation; skip frame */ }
    const dt = Date.now() - t0;
    if (dt < 85) await sleep(85 - dt);
  }
}

try {
  const offTarget = await browser.waitForTarget((t) => t.url().endsWith('offscreen.html'), { timeout: 30000 });
  const off = await offTarget.createCDPSession();
  for (let i = 0; i < 60; i++) {
    const r = await off.send('Runtime.evaluate', {
      expression: 'typeof __sero === "object" && __sero.Engine.models.length >= 2',
      returnByValue: true
    });
    if (r.result.value === true) break;
    await sleep(1000);
  }
  console.log('engine ready');

  for (const t of browser.targets()) {
    if (t.type() === 'page' && t.url().includes('setup.html')) (await t.page())?.close().catch(() => {});
  }

  const page = await browser.newPage();
  page.on('error', (e) => console.log('[page crash]', e.message));
  page.on('framenavigated', (f) => { if (f === page.mainFrame()) console.log('[nav]', f.url()); });
  capturePage = page;

  // AI-image feed (lexica.art is unreachable from this network; openart works)
  for (let attempt = 1; attempt <= 3; attempt++) {
    await page.goto('https://openart.ai/discovery', { waitUntil: 'networkidle2', timeout: 60000 }).catch(() => {});
    const ok = await page.evaluate(() => document.images.length > 3).catch(() => false);
    if (ok) break;
    console.log(`feed load attempt ${attempt} failed, retrying`);
    await sleep(3000);
  }
  await page.waitForSelector('img', { timeout: 30000 });

  // Inference runs about a second per image, so a grid of twenty needs ~20s to
  // resolve. Waiting for that ON camera is the dead air that made earlier cuts
  // look broken; waiting for it OFF camera means recording opens on a page
  // already covered in verdicts. Scroll speed is then capped to roughly the
  // rate new images can be scored, so the frame keeps moving without ever
  // outrunning the engine.
  const settle = async (ms, label) => {
    console.log(`settling ${label} (${ms / 1000}s, off camera)`);
    await sleep(ms);
  };
  const drift = async (steps, deltaY, gap) => {
    for (let i = 0; i < steps; i++) {
      await page.mouse.wheel({ deltaY }).catch(() => {});
      await sleep(gap);
    }
  };

  await settle(26000, 'AI feed');

  capturing = true;
  const loop = captureLoop();
  console.log('recording...');

  await drift(11, 115, 640);   // ~7s over already-scored AI images

  await page.goto('https://commons.wikimedia.org/wiki/Commons:Featured_pictures/Places/Natural', {
    waitUntil: 'domcontentloaded', timeout: 60000
  }).catch(() => {});
  capturing = false;           // don't film the load or the settle
  await loop;
  // This gallery holds ~800 images, so park on the band that will be filmed and
  // let exactly that band resolve before rolling again.
  await drift(6, 300, 250);
  await settle(34000, 'real-photo gallery');

  capturing = true;
  const loop2 = captureLoop();
  await drift(10, 80, 820);    // ~8s, slow enough that revealed rows arrive scored
  await sleep(1200);

  capturing = false;
  await loop2;
  console.log(`captured ${frameNo} frames`);
} finally {
  await browser.close();
}

execFileSync('ffmpeg', [
  '-y', '-framerate', '12', '-i', join(framesDir, 'f%05d.jpg'),
  '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21',
  join(root, 'demo.mp4')
], { stdio: 'inherit' });
console.log('wrote demo.mp4');
