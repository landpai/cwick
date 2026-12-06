#!/usr/bin/env node
/**
 * cwick 操作手册截图：用 CDP 直连 headless Chrome，注入登录 cookie，
 * 逐个视图截图（登录页/对话/应用/模型/日志/设置 + 音乐台），
 * 同时把每个页面的可见事实（标题、按钮、输入框占位符、链接）导出为 JSON，
 * 供软著手册证据使用。
 *
 * 用法：node tools/shoot-manual.js --out <截图目录> --base http://127.0.0.1:8001
 */
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const http = require('http');

const CHROME = path.join(
  process.env.HOME,
  'Library/Caches/ms-playwright/chromium-1248/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'
);

const argv = process.argv.slice(2);
const arg = (n, d) => {
  const i = argv.indexOf('--' + n);
  return i > -1 ? argv[i + 1] : d;
};
const OUT = arg('out', '/tmp/cwick-shots');
const BASE = arg('base', 'http://127.0.0.1:8001');
const W = Number(arg('w', 1440));
const H = Number(arg('h', 900));
const PORT = 9411;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function getJSON(url) {
  return new Promise((res, rej) => {
    http.get(url, (r) => {
      let d = '';
      r.on('data', (c) => (d += c));
      r.on('end', () => { try { res(JSON.parse(d)); } catch (e) { rej(e); } });
    }).on('error', rej);
  });
}

function postJSON(url, body) {
  return new Promise((res, rej) => {
    const u = new URL(url);
    const data = JSON.stringify(body);
    const req = http.request({
      hostname: u.hostname, port: u.port, path: u.pathname + u.search,
      method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) },
    }, (r) => {
      let d = '';
      r.on('data', (c) => (d += c));
      r.on('end', () => { try { res(JSON.parse(d)); } catch (e) { rej(e); } });
    });
    req.on('error', rej);
    req.write(data); req.end();
  });
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const login = await postJSON(BASE + '/v1/auth/login', { password: 'cwick-local' });
  if (!login.token) throw new Error('login failed: ' + JSON.stringify(login).slice(0, 200));

  const profile = '/tmp/cwick-shot-profile-' + Date.now();
  const chrome = spawn(CHROME, [
    '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
    '--remote-debugging-port=' + PORT, '--user-data-dir=' + profile,
    '--window-size=' + W + ',' + H, '--force-device-scale-factor=2',
    'about:blank',
  ], { stdio: 'ignore' });

  let target = null;
  for (let i = 0; i < 80; i++) {
    await sleep(250);
    try {
      const list = await getJSON(`http://127.0.0.1:${PORT}/json/list`);
      target = list.find((t) => t.type === 'page');
      if (target) break;
    } catch (e) {}
  }
  if (!target) { chrome.kill(); throw new Error('chrome not up'); }

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      m.error ? reject(new Error(m.error.message)) : resolve(m.result);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const mid = ++id;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
  });

  await send('Page.enable');
  await send('Runtime.enable');
  await send('Network.enable');
  await send('Emulation.setDeviceMetricsOverride', {
    width: W, height: H, deviceScaleFactor: 2, mobile: false,
  });

  const u = new URL(BASE);
  await send('Network.setCookie', {
    name: 'cwick_session', value: login.token, domain: u.hostname, path: '/',
    httpOnly: true, sameSite: 'Strict',
  });

  const facts = {};
  const capture = async (name, url, prep) => {
    await send('Page.navigate', { url });
    await sleep(900);
    await send('Runtime.evaluate', { expression: 'document.fonts.ready.then(()=>1)', awaitPromise: true });
    if (prep) { await send('Runtime.evaluate', { expression: prep, awaitPromise: true }); await sleep(700); }
    const shot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
    fs.writeFileSync(path.join(OUT, name + '.png'), Buffer.from(shot.data, 'base64'));
    const probe = await send('Runtime.evaluate', {
      returnByValue: true,
      expression: `(() => {
        const vis = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
          return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
        const txt = el => (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
        const buttons = [...document.querySelectorAll('button, [role=button], a.nav-item')]
          .filter(vis).map(txt).filter(t => t && t.length <= 20);
        const labels = [...document.querySelectorAll('input[placeholder], textarea[placeholder]')]
          .filter(vis).map(el => el.getAttribute('placeholder')).filter(Boolean);
        const heads = [...document.querySelectorAll('h1,h2,h3,.view-title,.kicker')]
          .filter(vis).map(txt).filter(t => t && t.length <= 40);
        const tables = [...document.querySelectorAll('table')].filter(vis)
          .map(tb => [...tb.querySelectorAll('th')].map(txt).filter(Boolean));
        const links = [...document.querySelectorAll('.link-row a, a[href^="/v1"]')]
          .filter(vis).map(a => a.getAttribute('href')).filter(Boolean);
        return { title: document.title, buttons: [...new Set(buttons)],
          labels: [...new Set(labels)], heads: [...new Set(heads)],
          tables, links: [...new Set(links)], text: document.body.innerText.slice(0, 4000) };
      })()`,
    });
    facts[name] = probe.result.value;
    console.log('shot', name, 'buttons', (probe.result.value.buttons || []).length);
  };

  const app = (id) => `${BASE}/?view=${id}`;

  // 1 登录页（不带 cookie 的独立上下文太麻烦，这里单独打开 /login 并清 cookie 前截图）
  await send('Network.clearBrowserCookies');
  await capture('01_login', BASE + '/login');
  // 恢复登录 cookie
  await send('Network.setCookie', {
    name: 'cwick_session', value: login.token, domain: u.hostname, path: '/',
    httpOnly: true, sameSite: 'Strict',
  });

  // 2 对话
  await capture('02_chat', BASE + '/', `(() => { const b=[...document.querySelectorAll('.nav-item')].find(x=>/对话/.test(x.innerText)); b&&b.click(); return 1; })()`);
  // 3 应用
  await capture('03_apps', BASE + '/', `(() => { const b=[...document.querySelectorAll('.nav-item')].find(x=>/应用/.test(x.innerText)); b&&b.click(); return 1; })()`);
  // 4 模型
  await capture('04_models', BASE + '/', `(() => { const b=[...document.querySelectorAll('.nav-item')].find(x=>/模型/.test(x.innerText)); b&&b.click(); return 1; })()`);
  // 5 日志
  await capture('05_logs', BASE + '/', `(() => { const b=[...document.querySelectorAll('.nav-item')].find(x=>/日志/.test(x.innerText)); b&&b.click(); return 1; })()`);
  // 6 设置
  await capture('06_settings', BASE + '/', `(() => { const b=[...document.querySelectorAll('.nav-item')].find(x=>/设置/.test(x.innerText)); b&&b.click(); return 1; })()`);
  // 7 音乐台
  await capture('07_music', BASE + '/apps/music/index.html');

  fs.writeFileSync(path.join(OUT, '_facts.json'), JSON.stringify(facts, null, 2), 'utf8');
  ws.close();
  chrome.kill();
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch (e) {}
  console.log('done ->', OUT);
  process.exit(0);
})().catch((e) => { console.error('FAILED:', e.message); process.exit(1); });
