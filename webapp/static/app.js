// 擴散模型工作室 —— 通用前端
//
// 只认事件协议，不认模型：
//   meta   {model,kind,block,unit,note}
//   step   {i,cands:[{x,state,score?}]}
//   commit {x}
//   stats  {tok_s,accept_rate,steps,acc,draft}
//   done   {...}
//   error  {msg}

const $ = (id) => document.getElementById(id);
const out = $('out');
const stepsEl = $('steps');
const form = $('form');
const btn = $('go');
const statusEl = $('status');

let es = null;
let modelInfo = null;
let committed = 0;
let freshSpan = null;
let runSteps = [];        // 本次生成的 step 事件（导出用）
let generating = false;   // 生成中：按钮变「停止」
let timer = null;         // 生成计时器

const KIND_LABEL = {
  speculative: '自投機',
  'block-diffusion': '區塊擴散',
  'masked-diffusion': '掩碼擴散',
  ar: '自回歸',
};

function setStat(id, v) { $(id).textContent = v; }

function showError(msg) {
  const el = $('err');
  if (!msg) { el.hidden = true; el.textContent = ''; return; }
  el.hidden = false;
  el.textContent = '⚠ ' + msg;
}

// ── 历史记录（localStorage，刷新不丢）──────────────
const HIST_KEY = 'studio_history_v1';
function loadHist() {
  try { return JSON.parse(localStorage.getItem(HIST_KEY) || '[]'); } catch (_) { return []; }
}
function saveHist(entry) {
  const h = loadHist();
  h.unshift(entry);
  try { localStorage.setItem(HIST_KEY, JSON.stringify(h.slice(0, 12))); } catch (_) {}
  renderHist();
}
function renderHist() {
  const sel = $('hist');
  const h = loadHist();
  sel.innerHTML = '<option value="">歷史…</option>';
  h.forEach((e, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    const t = (e.prompt || '').slice(0, 22);
    o.textContent = `${t}${e.prompt && e.prompt.length > 22 ? '…' : ''} · ${e.model}`;
    sel.appendChild(o);
  });
  sel.disabled = h.length === 0;
}
$('hist').addEventListener('change', (e) => {
  const h = loadHist();
  const item = h[parseInt(e.target.value, 10)];
  e.target.value = '';
  if (!item) return;
  $('prompt').value = item.prompt;
  $('n').value = item.n;
  out.innerText = item.text;
  $('copy').disabled = !item.text;
  statusEl.textContent = `歷史 · ${item.model} · ${item.tokens || 0} tok`;
});

let lastBlk = null;   // 上一行的块号，用于画块分隔线
let prevCands = [];   // 上一步的候选状态，用来标出「这步刚定稿的」

function reset() {
  lastBlk = null;
  prevCands = [];
  out.innerHTML = '';
  stepsEl.innerHTML = '';
  committed = 0;
  freshSpan = null;
  ['s-toks', 's-rate', 's-steps', 's-ad'].forEach((k) => setStat(k, '–'));
  $('copy').disabled = true;
  $('export').disabled = true;
  runSteps = [];
  showError('');
  // 生成开始了：收起 onboarding，露出输出区、图例和统计
  $('out').hidden = false;
  $('onboard').hidden = true;
  $('legend').hidden = false;
  $('stats').hidden = false;
}

function setBusy(on) {
  generating = on;
  btn.textContent = on ? '停止' : '生成';
  btn.classList.toggle('stop', on);
  btn.disabled = false;
  if (!on) { clearInterval(timer); timer = null; }
}

function stopGen(msg) {
  if (es) { es.close(); es = null; }
  setBusy(false);
  $('copy').disabled = !out.innerText.trim();
  $('export').disabled = !runSteps.length;
  if (msg) statusEl.textContent = msg;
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

function renderStep(ev) {
  runSteps.push(ev);
  const row = document.createElement('div');
  row.className = 'step';
  // 块切换：插一行块标题（比一道细线清楚），首行再加 blk-start
  if (ev.blk != null && ev.blk !== lastBlk) {
    const bh = document.createElement('div');
    bh.className = 'blk-head';
    bh.textContent = `塊 b${ev.blk}`;
    stepsEl.appendChild(bh);
    lastBlk = ev.blk;
  }

  const head = document.createElement('div');
  head.className = 'step-head';
  const cands = ev.cands || [];
  const acc = cands.filter((c) => c.state === 'accept').length;
  const pct = cands.length ? (acc / cands.length) * 100 : 0;
  const blkTag = (ev.blk != null && ev.blk >= 0)
    ? `<span class="blk">b${ev.blk}</span>` : '';
  // 块内进度条：比 6/8 这种数字更一眼看懂
  head.innerHTML =
    `<span class="idx">#${ev.i}</span>` + blkTag +
    `<span class="ratio">${acc}/${cands.length}</span>` +
    `<span class="bar"><i style="width:${pct}%"></i></span>`;
  row.appendChild(head);

  const body = document.createElement('div');
  body.className = 'step-body';
  cands.forEach((c, i) => {
    const chip = document.createElement('span');
    const ok = c.state === 'accept';
    // 「这步刚定稿的」有两种来源：
    //   ① 通用：上一步还是 pending、这一步 accept（Clover / Basil）
    //   ② 引擎自报：cand.chg = 1（FLUNG，块内所有位置同时在变）
    const prev = prevCands[i];
    const just = (ok && prev && prev.state !== 'accept') || c.chg === 1;
    chip.className = 'chip ' + (ok ? 'ok' : c.state === 'pending' ? 'pend' : 'bad')
                   + (just ? ' just' : '');
    if (c.x === '' || c.x === '\n') {
      chip.classList.add('empty');
      chip.textContent = c.x === '\n' ? '⏎' : '·';
    } else {
      chip.textContent = c.x;
    }
    if (c.score != null) {
      const s = document.createElement('i');
      s.className = 'score';
      s.textContent = (c.score * 100).toFixed(0);
      chip.appendChild(s);
    }
    body.appendChild(chip);
    if (!ok && c.state !== 'pending') {
      setTimeout(() => chip.classList.add('fading'), 500);
    }
  });
  row.appendChild(body);
  prevCands = cands;

  stepsEl.appendChild(row);
  stepsEl.scrollTop = stepsEl.scrollHeight;

  // 太长了就丢掉最老的（保留最近 60 步）
  while (stepsEl.children.length > 60) stepsEl.removeChild(stepsEl.firstChild);
}

function applyMeta(m) {
  modelInfo = m;
  $('kind').textContent = KIND_LABEL[m.kind] || m.kind || '';
  $('l-steps').textContent = m.kind === 'block-diffusion' ? '去噪步' : '步數';
  $('steps-hint').textContent = m.note
    || `每一步並行提出若干候選，綠=採納、灰=丟棄`;
  const parts = [];
  if (m.block) parts.push(`塊 ${m.block}`);
  if (m.unit) parts.push(m.unit);
  $('model-info').textContent = parts.join(' · ');
  $('model').title = m.note || '';
  const isSpec = m.kind === 'speculative';
  $('stat-rate').style.display = isSpec ? '' : 'none';
  $('stat-ad').style.display = isSpec ? '' : 'none';
}

function generate(prompt, n, model) {
  if (es) { es.close(); es = null; }
  reset();
  setBusy(true);
  const t0 = Date.now();
  clearInterval(timer);
  timer = setInterval(() => {
    statusEl.textContent = `生成中… ${Math.floor((Date.now() - t0) / 1000)}s`;
  }, 1000);
  statusEl.textContent = '生成中… 0s';

  es = new EventSource(
    `/api/gen?model=${encodeURIComponent(model)}&prompt=${encodeURIComponent(prompt)}&n=${n}`
  );

  es.addEventListener('meta', (e) => applyMeta(JSON.parse(e.data)));

  es.addEventListener('commit', (e) => appendText(JSON.parse(e.data).x));

  es.addEventListener('step', (e) => renderStep(JSON.parse(e.data)));

  es.addEventListener('stats', (e) => {
    const s = JSON.parse(e.data);
    if (s.tok_s != null) setStat('s-toks', s.tok_s.toFixed(1));
    if (s.accept_rate != null) setStat('s-rate', s.accept_rate.toFixed(1));
    if (s.steps != null) setStat('s-steps', s.steps);
    if (s.acc != null && s.draft != null) setStat('s-ad', `${s.acc}/${s.draft}`);
  });

  es.addEventListener('info', (e) => {
    let m = '';
    try { m = JSON.parse(e.data).msg || ''; } catch (_) {}
    if (m) statusEl.textContent = 'ℹ ' + m;
  });

  es.addEventListener('error', (e) => {
    let msg = '連接中斷';
    try { msg = JSON.parse(e.data).msg || msg; } catch (_) {}
    statusEl.textContent = '⚠ ' + msg;
    showError(msg);
    if (es) { es.close(); es = null; }
    setBusy(false);
    if (!out.innerText.trim()) {
      $('onboard').hidden = false;
      $('out').hidden = true;
      $('legend').hidden = true;
    }
  });

  es.addEventListener('done', (e) => {
    const d = JSON.parse(e.data);
    statusEl.textContent =
      `完成 · ${d.tokens} tok / ${d.sec}s · ${d.steps || 0} 步` +
      (d.accept_rate != null ? ` · 接受 ${d.accept_rate}%` : '');
    if (d.tok_s != null) setStat('s-toks', d.tok_s.toFixed(1));
    if (d.accept_rate != null) setStat('s-rate', d.accept_rate.toFixed(1));
    if (d.steps != null) setStat('s-steps', d.steps);
    if (es) { es.close(); es = null; }
    setBusy(false);
    const txt = out.innerText.trim();
    $('copy').disabled = !txt;
    $('export').disabled = !runSteps.length;
    if (txt) {
      saveHist({ prompt: $('prompt').value.trim(), model: $('model').value,
                 n: parseInt($('n').value, 10) || 160, text: txt,
                 tokens: d.tokens, ts: Date.now() });
    }
  });
}

let MODELS = [];

function renderModelCards() {
  const box = $('models');
  box.innerHTML = '';
  MODELS.forEach((m) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'mcard' + (m.id === $('model').value ? ' active' : '');
    b.dataset.id = m.id;
    b.title = m.note || '';
    b.innerHTML = `<span class="mname">${m.name}</span>` +
      `<span class="mmeta">${KIND_LABEL[m.kind] || m.kind || ''}${m.block ? ' · 塊 ' + m.block : ''}</span>`;
    b.addEventListener('click', () => selectModel(m.id));
    box.appendChild(b);
  });
}

function selectModel(id) {
  const sel = $('model');
  if (sel.value === id) return;
  sel.value = id;
  document.querySelectorAll('.mcard').forEach((c) => {
    c.classList.toggle('active', c.dataset.id === id);
  });
  sel.dispatchEvent(new Event('change'));
}

async function loadModels() {
  // 返回 promise，供 ?auto=1 等待
  try {
    const r = await fetch('/api/models');
    const data = await r.json();
    MODELS = data.models || [];
    const sel = $('model');
    sel.innerHTML = '';
    MODELS.forEach((m) => {
      const o = document.createElement('option');
      o.value = m.id;
      o.textContent = m.name;
      sel.appendChild(o);
    });
    // 默认选 mock（演示用）—— 第一次打开不该选中需要 GPU 的模型
    const def = MODELS.find((m) => m.id === 'mock') || MODELS[0];
    if (def) {
      sel.value = def.id;
      applyMeta(def);
    }
    renderModelCards();
  } catch (e) {
    statusEl.textContent = '⚠ 取模型清單失敗';
  }
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  if (generating) { stopGen('已停止'); return; }
  const p = $('prompt').value.trim();
  if (!p) { $('prompt').focus(); return; }
  const nv = parseInt($('n').value, 10) || 160;
  syncUrl(p, nv, $('model').value);
  generate(p, nv, $('model').value);
});

$('export').addEventListener('click', () => {
  const data = {
    model: $('model').value, prompt: $('prompt').value.trim(),
    n: parseInt($('n').value, 10) || 160,
    text: out.innerText.trim(), steps: runSteps,
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `studio-${$('model').value}-${Date.now()}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// 提示词历史：↑ 键回填上一次的提示词
$('prompt').addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowUp') return;
  const h = loadHist().map((x) => x.prompt).filter(Boolean);
  if (!h.length) return;
  e.preventDefault();
  const i = promptHistIdx < 0 ? 0 : Math.min(h.length - 1, promptHistIdx + 1);
  promptHistIdx = i;
  $('prompt').value = h[i];
});
let promptHistIdx = -1;
$('prompt').addEventListener('input', () => { promptHistIdx = -1; });

document.querySelectorAll('.examples button').forEach((b) => {
  b.addEventListener('click', () => {
    $('prompt').value = b.dataset.p || '';
    if (form.requestSubmit) form.requestSubmit();
    else form.dispatchEvent(new Event('submit', { cancelable: true }));
  });
});

$('copy').addEventListener('click', async () => {
  const txt = out.innerText.trim();
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    const b = $('copy');
    b.textContent = '已複製'; b.classList.add('done');
    setTimeout(() => { b.textContent = '複製'; b.classList.remove('done'); }, 1500);
  } catch (_) {}
});

// 快捷键：Esc 停止 / Ctrl(⌘)+Enter 生成
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && generating) { stopGen('已停止'); }
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event('submit'));
  }
});

function syncUrl(prompt, n, model) {
  try {
    const q = new URLSearchParams();
    q.set('prompt', prompt); q.set('n', String(n)); q.set('model', model);
    history.replaceState(null, '', '?' + q.toString());
  } catch (_) {}
}

$('model').addEventListener('change', () => {
  document.querySelectorAll('.mcard').forEach((c) => {
    c.classList.toggle('active', c.dataset.id === $('model').value);
  });
  const opt = $('model').selectedOptions[0];
  if (opt) {
    // 从清单里找回 meta
    fetch('/api/models').then((r) => r.json()).then((d) => {
      const m = d.models.find((x) => x.id === opt.value);
      if (m) applyMeta(m);
    });
  }
});

$('prompt').value = 'Write a Python function that checks whether a number is prime.';
renderHist();
loadModels().then(() => {
  // ?auto=1&model=basil&n=64 —— 打开就自动跑一次（演示/截图用）
  const q = new URLSearchParams(location.search);
  if (q.get('prompt')) $('prompt').value = q.get('prompt');
  if (q.get('n')) $('n').value = parseInt(q.get('n'), 10) || 160;
  if (q.get('model') && [...$('model').options].some((o) => o.value === q.get('model'))) {
    selectModel(q.get('model'));
  }
  if (q.get('auto') === '1') {
    const m = q.get('model');
    if (m && [...$('model').options].some((o) => o.value === m)) selectModel(m);
    const n = parseInt(q.get('n') || '64', 10);
    $('n').value = n;
    setTimeout(() => generate($('prompt').value, n, $('model').value), 150);
  }
});


// ── 拖动分栏 ─────────────────────────────────────────
(function () {
  const sp = document.getElementById('splitter');
  const main = document.querySelector('main');
  if (!sp || !main) return;
  let dragging = false;
  sp.addEventListener('mousedown', (e) => {
    dragging = true; sp.classList.add('dragging');
    e.preventDefault();
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    const w = Math.max(260, Math.min(760, window.innerWidth - e.clientX - 3));
    main.style.setProperty('--right-w', w + 'px');
  });
  window.addEventListener('mouseup', () => {
    if (!dragging) return;
    dragging = false; sp.classList.remove('dragging');
    try { localStorage.setItem('studio_right_w', main.style.getPropertyValue('--right-w')); } catch (_) {}
  });
  try {
    const saved = localStorage.getItem('studio_right_w');
    if (saved) main.style.setProperty('--right-w', saved);
  } catch (_) {}
})();


// ── API 弹窗 ──────────────────────────────────────────
let apiLang = 'curl';

function apiBase() { return location.origin + '/v1'; }

function apiSnippet(lang) {
  const base = apiBase();
  const model = $('model').value || 'mock';
  const prompt = ($('prompt').value || 'Hello').replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\n/g, ' ');
  const n = Math.min(parseInt($('n').value, 10) || 64, 256);

  if (lang === 'curl') {
    return `curl ${base}/chat/completions \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{\n` +
      `    "model": "${model}",\n` +
      `    "messages": [{"role": "user", "content": "${prompt}"}],\n` +
      `    "max_tokens": ${n}\n` +
      `  }'`;
  }
  if (lang === 'python') {
    return `from openai import OpenAI\n\n` +
      `client = OpenAI(base_url="${base}", api_key="EMPTY")\n` +
      `resp = client.chat.completions.create(\n` +
      `    model="${model}",\n` +
      `    messages=[{"role": "user", "content": "${prompt}"}],\n` +
      `    max_tokens=${n},\n` +
      `)\n` +
      `print(resp.choices[0].message.content)`;
  }
  return `const res = await fetch("${base}/chat/completions", {\n` +
    `  method: "POST",\n` +
    `  headers: { "Content-Type": "application/json" },\n` +
    `  body: JSON.stringify({\n` +
    `    model: "${model}",\n` +
    `    messages: [{ role: "user", content: "${prompt}" }],\n` +
    `    max_tokens: ${n},\n` +
    `  }),\n` +
    `});\n` +
    `const data = await res.json();\n` +
    `console.log(data.choices[0].message.content);`;
}

function renderApiSnippet() {
  $('apiCode').textContent = apiSnippet(apiLang);
  document.querySelectorAll('#apiTabs button').forEach((b) => {
    b.classList.toggle('on', b.dataset.lang === apiLang);
  });
}

function openApi() {
  $('apiBase').textContent = apiBase();
  $('apiTryOut').hidden = true;
  renderApiSnippet();
  $('apiModal').hidden = false;
}

$('apiBtn').addEventListener('click', openApi);
$('apiClose').addEventListener('click', () => { $('apiModal').hidden = true; });
$('apiModal').addEventListener('click', (e) => {
  if (e.target === $('apiModal')) $('apiModal').hidden = true;
});
document.querySelectorAll('#apiTabs button').forEach((b) => {
  b.addEventListener('click', () => { apiLang = b.dataset.lang; renderApiSnippet(); });
});
$('apiCopyBase').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(apiBase()); } catch (_) {}
  $('apiCopyBase').textContent = '已複製';
  setTimeout(() => { $('apiCopyBase').textContent = '複製'; }, 1200);
});
$('apiCopyCode').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('apiCode').textContent); } catch (_) {}
  $('apiCopyCode').textContent = '已複製';
  setTimeout(() => { $('apiCopyCode').textContent = '複製代碼'; }, 1200);
});
$('apiTry').addEventListener('click', async () => {
  const out = $('apiTryOut');
  out.hidden = false;
  out.textContent = '請求中…';
  const t0 = Date.now();
  try {
    const r = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: $('model').value,
        messages: [{ role: 'user', content: $('prompt').value.trim() || 'hi' }],
        max_tokens: Math.min(parseInt($('n').value, 10) || 64, 64),
      }),
    });
    const d = await r.json();
    out.textContent = `HTTP ${r.status} · ${Date.now() - t0} ms\n` +
      JSON.stringify(d, null, 2).slice(0, 1800);
  } catch (e) {
    out.textContent = '請求失敗：' + e;
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !$('apiModal').hidden) { $('apiModal').hidden = true; }
});
