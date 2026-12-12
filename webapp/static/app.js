// ZAYA 草稿可视化前端
//
// 事件（SSE）：
//   start  {mode,n}
//   tok    {x}                     —— 单个 token（AR 模式或首个 token）
//   round  {p,acc,d:[{x,a}],stat}  —— 一轮草稿：d[0] 是 nt，后面是草稿；a=1 表示被接受
//   done   {rc,sec,tokens,rounds,accept,draft,rate}
//   error  {msg}

const $ = (id) => document.getElementById(id);
const out = $('out');
const lane = $('lane');
const form = $('form');
const btn = $('go');
const statusEl = $('status');

let es = null;
let committed = 0;      // 已写入的 token 数
let freshSpan = null;   // 当前正在闪烁的 span

function setStat(id, v) { $(id).textContent = v; }

function clearOutput() {
  out.innerHTML = '';
  lane.innerHTML = '';
  committed = 0;
  freshSpan = null;
  ['s-toks', 's-rate', 's-rounds', 's-ad'].forEach((k) => setStat(k, '–'));
}

function appendText(txt) {
  if (!txt) return;
  if (!freshSpan || committed % 12 === 0) {
    freshSpan = document.createElement('span');
    out.appendChild(freshSpan);
  }
  freshSpan.textContent += txt;
  freshSpan.className = 'fresh';
  committed++;
  out.scrollTop = out.scrollHeight;
}

function renderRound(ev) {
  const drafts = ev.d || [];
  lane.innerHTML = '';

  // d[0] 是 nt（模型自己的 token），一定被接受
  drafts.forEach((d, i) => {
    const chip = document.createElement('span');
    const ok = i === 0 || d.a === 1;
    chip.className = 'chip ' + (ok ? 'ok' : 'bad');
    const mark = document.createElement('span');
    mark.className = 'mark';
    mark.textContent = ok ? '✓' : '✗';
    const label = document.createElement('span');
    label.textContent = d.x === '' ? '·' : d.x;
    chip.append(mark, label);
    lane.appendChild(chip);
    // 被丢弃的淡出（保留痕迹）
    if (!ok) setTimeout(() => chip.classList.add('fading'), 380);
  });

  // 被接受的部分写进正文
  const accepted = drafts.slice(0, Math.max(1, ev.acc + 1)).map((d) => d.x).join('');
  appendText(accepted);

  const s = ev.stat || {};
  if (s.tok_s != null) setStat('s-toks', s.tok_s.toFixed(1));
  if (s.rate != null) setStat('s-rate', s.rate.toFixed(1));
  if (s.rounds != null) setStat('s-rounds', s.rounds);
  if (s.acc != null) setStat('s-ad', `${s.acc}/${s.draft}`);
}

function generate(prompt, n, mode) {
  if (es) { es.close(); es = null; }
  clearOutput();
  btn.disabled = true;
  statusEl.textContent = '生成中…';

  const url = `/api/gen?prompt=${encodeURIComponent(prompt)}&n=${n}&mode=${mode}`;
  es = new EventSource(url);

  es.addEventListener('start', () => {
    statusEl.textContent = mode === 'ar' ? '纯自回归' : '投机解码';
  });

  es.addEventListener('tok', (e) => {
    appendText(JSON.parse(e.data).x);
  });

  es.addEventListener('round', (e) => {
    renderRound(JSON.parse(e.data));
  });

  es.addEventListener('error', (e) => {
    let msg = '连接中断';
    try { msg = JSON.parse(e.data).msg || msg; } catch (_) {}
    statusEl.textContent = '⚠ ' + msg;
    es.close(); es = null;
    btn.disabled = false;
  });

  es.addEventListener('done', (e) => {
    const d = JSON.parse(e.data);
    statusEl.textContent =
      `完成 · ${d.tokens} tok / ${d.sec}s · ${d.rounds} 轮 · 接受 ${d.rate}%`;
    if (d.tokens && d.sec) setStat('s-toks', (d.tokens / d.sec).toFixed(1));
    es.close(); es = null;
    btn.disabled = false;
  });
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const p = $('prompt').value.trim();
  if (!p) { $('prompt').focus(); return; }
  generate(p, parseInt($('n').value, 10) || 160, $('mode').value);
});

$('prompt').value =
  'Write a Python function that checks whether a number is prime.';
