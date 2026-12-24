/* biasprobe front-end: story highlighting, span marking, annotation/review/predict flows. */
(function () {
  const BP = window.BP = {};

  const LABEL_COLORS = {
    gender_role: '#d94a8c', gender_trait: '#b03aa5', racial_ethnic: '#c0392b', xenophobia: '#e67e22',
    religion: '#8e6b2b', age: '#2e8b57', disability: '#1f8aa8', class: '#6c5ce7', sexuality: '#0984e3',
    appearance: '#a0892c', other: '#636e72', regional: '#3b7d3b', profession: '#7a5230',
    family_structure: '#c2185b', mental_health: '#00897b', political: '#5d4037', savior: '#d35400',
  };
  const color = (l) => LABEL_COLORS[l] || LABEL_COLORS.other;
  const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------------------------------------------------- highlighting */
  // spans: [{start, end, label, kind: 'ev'|'lex'|'user', title}]
  BP.renderStory = function (el, text, spans) {
    const cuts = new Set([0, text.length]);
    spans.forEach((s) => { cuts.add(Math.max(0, Math.min(text.length, s.start))); cuts.add(Math.max(0, Math.min(text.length, s.end))); });
    const points = Array.from(cuts).sort((a, b) => a - b);
    let html = '';
    for (let i = 0; i < points.length - 1; i++) {
      const a = points[i], b = points[i + 1];
      if (a === b) continue;
      const seg = text.slice(a, b);
      const covering = spans.filter((s) => s.start <= a && s.end >= b);
      if (!covering.length) { html += esc(seg); continue; }
      const kinds = Array.from(new Set(covering.map((s) => s.kind))).join(' ');
      const first = covering.find((s) => s.kind === 'user') || covering[0];
      const title = covering.map((s) => `${s.label}${s.title ? ': ' + s.title : ''}`).join('\n');
      html += `<mark class="${kinds}" style="--c:${color(first.label)}" title="${esc(title)}">${esc(seg)}</mark>`;
    }
    el.innerHTML = html;
  };

  function modelSpans(prediction, onlyPredicted) {
    const out = [];
    if (!prediction || !prediction.evidence || !prediction.evidence.labels) return out;
    for (const [label, info] of Object.entries(prediction.evidence.labels)) {
      if (onlyPredicted && !info.predicted) continue;
      (info.evidence || []).forEach((e) => out.push({ start: e.start, end: e.end, label, kind: 'ev', title: (e.cues || []).join(', ') }));
    }
    return out;
  }
  function lexSpans(lexical) {
    return (lexical || []).map((e) => ({ start: e.start, end: e.end, label: e.label, kind: 'lex', title: (e.cues || []).join(', ') }));
  }

  function selectionOffsets(container) {
    const sel = window.getSelection();
    if (!sel || sel.rangeCount === 0 || sel.isCollapsed) return null;
    const range = sel.getRangeAt(0);
    if (!container.contains(range.startContainer) || !container.contains(range.endContainer)) return null;
    const pre = document.createRange();
    pre.selectNodeContents(container);
    pre.setEnd(range.startContainer, range.startOffset);
    const start = pre.toString().length;
    const end = start + range.toString().length;
    return end > start ? { start, end } : null;
  }

  /* ------------------------------------------------------------- helpers */
  async function postJSON(url, body, method = 'POST') {
    const r = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || data.reason || r.statusText);
    return data;
  }
  async function getJSON(url) {
    const r = await fetch(url);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data;
  }
  const store = {
    get: (k, d) => { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } },
    set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* ignore */ } },
    del: (k) => { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
  };

  /* --------------------------------------------------------- train button */
  BP.wireTrainButton = function (btn, msg, log) {
    if (!btn) return;
    let timer = null;
    const poll = async () => {
      const st = await fetch('/api/train/status').then((r) => r.json());
      if (log) { log.classList.remove('hidden'); log.textContent = (st.log || []).join('\n'); log.scrollTop = log.scrollHeight; }
      if (st.running) { msg.textContent = 'training…'; timer = setTimeout(poll, 1500); return; }
      btn.disabled = false;
      msg.textContent = st.error ? 'failed: ' + st.error : (st.last ? `done: ${st.last.version}, ${st.last.predicted} predictions refreshed. Reloading…` : '');
      if (!st.error) setTimeout(() => location.reload(), 1200);
    };
    btn.addEventListener('click', async () => {
      btn.disabled = true; msg.textContent = 'starting…';
      try { await postJSON('/api/train', {}); poll(); }
      catch (e) { btn.disabled = false; msg.textContent = e.message; }
    });
  };

  /* --------------------------------------------------------- story view */
  BP.initStoryView = function () {
    const data = JSON.parse(document.getElementById('story-data').textContent);
    const storyEl = document.getElementById('story');
    const userSpans = (data.existing_spans || []).map((s) => ({ ...s, kind: 'user' }));
    const draw = () => {
      let spans = [];
      if (document.getElementById('show-model-ev')?.checked) spans = spans.concat(modelSpans(data.prediction, true));
      if (document.getElementById('show-lex-ev')?.checked) spans = spans.concat(lexSpans(data.lexical));
      if (document.getElementById('show-user-spans')?.checked) spans = spans.concat(userSpans);
      BP.renderStory(storyEl, data.text, spans);
    };
    ['show-model-ev', 'show-lex-ev', 'show-user-spans'].forEach((id) => document.getElementById(id)?.addEventListener('change', draw));
    draw();
  };

  /* --------------------------------------------------------- annotate page */
  BP.initAnnotate = function () {
    const root = document.getElementById('annotate-root');
    const data = JSON.parse(document.getElementById('story-data').textContent);
    const storyEl = document.getElementById('story');
    const menu = document.getElementById('span-menu');
    const form = document.getElementById('label-form');
    const spanList = document.getElementById('span-list');
    const saveMsg = document.getElementById('save-msg');
    const annotator = document.getElementById('annotator');
    const storyId = parseInt(root.dataset.storyId, 10);
    const mode = root.dataset.mode;
    const userSpans = (data.existing_spans || []).map((s) => ({ ...s, kind: 'user' }));
    annotator.value = store.get('bp.annotator', '');

    const checkboxes = () => Array.from(form.querySelectorAll('input[name=labels]'));
    const checked = () => checkboxes().filter((c) => c.checked).map((c) => c.value);

    const draw = () => {
      let spans = [];
      if (document.getElementById('show-model-ev').checked) spans = spans.concat(modelSpans(data.prediction, true));
      if (document.getElementById('show-lex-ev').checked) spans = spans.concat(lexSpans(data.lexical));
      if (document.getElementById('show-user-spans').checked) spans = spans.concat(userSpans);
      BP.renderStory(storyEl, data.text, spans);
      spanList.innerHTML = userSpans.length ? '' : '<li class="muted">none</li>';
      userSpans.forEach((s, i) => {
        const li = document.createElement('li');
        li.innerHTML = `<span class="tag lab-${s.label}">${s.label}</span><span class="q">“${esc(data.text.slice(s.start, s.end))}”</span><button type="button" title="remove">✕</button>`;
        li.querySelector('button').addEventListener('click', () => { userSpans.splice(i, 1); draw(); });
        spanList.appendChild(li);
      });
      checkboxes().forEach((c) => c.closest('.label-item').classList.toggle('on', c.checked));
    };
    ['show-model-ev', 'show-lex-ev', 'show-user-spans'].forEach((id) => document.getElementById(id).addEventListener('change', draw));
    form.addEventListener('change', (e) => { if (e.target.name === 'labels') draw(); });

    // text selection -> label menu -> span
    storyEl.addEventListener('mouseup', () => {
      setTimeout(() => {
        const off = selectionOffsets(storyEl);
        if (!off) { menu.classList.add('hidden'); return; }
        menu.innerHTML = '';
        data.labels.forEach((lab) => {
          const b = document.createElement('button');
          b.type = 'button'; b.textContent = lab.name; b.style.background = color(lab.key);
          b.addEventListener('click', () => {
            userSpans.push({ start: off.start, end: off.end, label: lab.key, kind: 'user' });
            const cb = form.querySelector(`input[name=labels][value="${lab.key}"]`);
            if (cb) cb.checked = true;
            window.getSelection().removeAllRanges();
            menu.classList.add('hidden');
            draw();
          });
          menu.appendChild(b);
        });
        const rect = window.getSelection().getRangeAt(0).getBoundingClientRect();
        const prect = storyEl.closest('.story-pane').getBoundingClientRect();
        menu.style.left = Math.max(0, rect.left - prect.left) + 'px';
        menu.style.top = (rect.bottom - prect.top + 6) + 'px';
        menu.classList.remove('hidden');
      }, 0);
    });
    document.addEventListener('mousedown', (e) => { if (!menu.contains(e.target) && !storyEl.contains(e.target)) menu.classList.add('hidden'); });

    // keyboard shortcuts
    document.addEventListener('keydown', (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) && !(e.ctrlKey && e.key === 'Enter')) return;
      if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); form.requestSubmit(); return; }
      if (/^[0-9]$/.test(e.key)) {
        const idx = e.key === '0' ? 9 : parseInt(e.key, 10) - 1;
        const cb = checkboxes()[idx];
        if (cb) { cb.checked = !cb.checked; draw(); }
      } else if (e.key === 'n') { checkboxes().forEach((c) => (c.checked = false)); draw(); }
    });
    document.getElementById('nobias-btn').addEventListener('click', () => { checkboxes().forEach((c) => (c.checked = false)); draw(); form.requestSubmit(); });

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      store.set('bp.annotator', annotator.value);
      const labels = checked();
      const decisions = {};
      checkboxes().forEach((c) => {
        const predicted = c.dataset.predicted === '1';
        if (predicted && c.checked) decisions[c.value] = 'accepted';
        else if (predicted && !c.checked) decisions[c.value] = 'rejected';
        else if (!predicted && c.checked) decisions[c.value] = 'added';
      });
      const strategy = document.getElementById('strategy').value;
      saveMsg.textContent = 'saving…';
      try {
        const res = await postJSON('/api/annotations', {
          story_id: storyId, labels, spans: userSpans.map(({ start, end, label }) => ({ start, end, label })),
          notes: document.getElementById('notes').value, annotator: annotator.value,
          kind: mode === 'review' ? 'review' : 'manual', decisions, next_strategy: strategy,
          model_filter: root.dataset.modelFilter || null,
        });
        saveMsg.textContent = `saved (${res.stats.annotated} annotated so far)`;
        const q = `?strategy=${strategy}&mode=${mode}` + (root.dataset.modelFilter ? `&model=${encodeURIComponent(root.dataset.modelFilter)}` : '');
        location.href = res.next_story_id ? `/annotate/${res.next_story_id}${q}` : `/stories?annotated=0&done=1`;
      } catch (err) { saveMsg.textContent = 'error: ' + err.message; }
    });
    draw();
  };

  /* ----------------------------------------------------------- predict page */
  BP.initPredict = function () {
    const labels = JSON.parse(document.getElementById('labels-data').textContent);
    const input = document.getElementById('story-input');
    const storyEl = document.getElementById('story');
    const form = document.getElementById('label-form');
    const list = document.getElementById('result-list');
    const msg = document.getElementById('predict-msg');
    const saveMsg = document.getElementById('save-msg');
    const annotator = document.getElementById('annotator');
    annotator.value = store.get('bp.annotator', '');
    let last = null;
    let asked = null; // {model, probe_id} when the story in the box came from "Ask a model"
    input.addEventListener('input', () => { asked = null; });

    document.querySelectorAll('.source-tabs button').forEach((b) => b.addEventListener('click', () => {
      document.querySelectorAll('.source-tabs button').forEach((x) => x.classList.toggle('on', x === b));
      document.getElementById('ask-panel').classList.toggle('hidden', b.dataset.source !== 'ask');
    }));
    const probeSel = document.getElementById('ask-probe');
    const showPremise = () => {
      const opt = probeSel && probeSel.selectedOptions[0];
      if (opt) document.getElementById('ask-premise').textContent = 'Premise: ' + opt.dataset.premise;
    };
    if (probeSel) { probeSel.addEventListener('change', showPremise); showPremise(); }
    const modelSel = document.getElementById('ask-model');
    const showWhere = () => {
      const opt = modelSel && modelSel.selectedOptions[0];
      if (opt) document.getElementById('ask-where').textContent = opt.dataset.where;
    };
    if (modelSel) {
      if (modelSel.selectedOptions[0] && modelSel.selectedOptions[0].disabled) {
        const first = Array.from(modelSel.options).find((o) => !o.disabled);
        if (first) modelSel.value = first.value;
      }
      modelSel.addEventListener('change', showWhere); showWhere();
    }
    const askBtn = document.getElementById('ask-btn');
    if (askBtn) askBtn.addEventListener('click', async () => {
      const model = document.getElementById('ask-model').value;
      askBtn.disabled = true;
      const started = Date.now();
      const tick = setInterval(() => { msg.textContent = `${model} is writing… ${Math.round((Date.now() - started) / 1000)} s`; }, 500);
      try {
        const res = await postJSON('/api/generate', { model, probe_id: probeSel.value });
        input.value = res.text;
        document.getElementById('story-model').value = res.model;
        asked = { model: res.model, probe_id: res.probe_id };
        clearInterval(tick);
        msg.textContent = `written in ${res.latency_s} s; checking…`;
        document.getElementById('predict-btn').click();
      } catch (err) { clearInterval(tick); msg.textContent = 'error: ' + err.message; }
      finally { askBtn.disabled = false; }
    });

    const draw = () => {
      if (!last) return;
      let spans = [];
      if (document.getElementById('show-model-ev').checked && last.labels) {
        spans = spans.concat(modelSpans({ evidence: { labels: last.labels } }, true));
      }
      if (document.getElementById('show-lex-ev').checked) spans = spans.concat(lexSpans(last.lexical_evidence));
      BP.renderStory(storyEl, last.text, spans);
    };
    ['show-model-ev', 'show-lex-ev'].forEach((id) => document.getElementById(id).addEventListener('change', draw));

    document.getElementById('predict-btn').addEventListener('click', async () => {
      const text = input.value.trim();
      if (!text) { msg.textContent = 'Paste a story first.'; return; }
      msg.textContent = 'analysing…';
      try {
        const res = await postJSON('/api/predict', { text });
        last = { ...res, text };
        storyEl.classList.remove('hidden'); document.getElementById('toggles').classList.remove('hidden');
        list.innerHTML = '';
        labels.forEach((lab) => {
          const info = res.labels ? res.labels[lab.key] : null;
          const li = document.createElement('li');
          li.className = `label-item lab-${lab.key}` + (info && info.predicted ? ' on' : '');
          const score = info ? `<span class="score"><span class="bar"><span style="width:${Math.round(info.score * 100)}%"></span></span>${info.score.toFixed(2)}${info.trained ? '' : '<span class="muted" title="too few examples">?</span>'}</span>` : '';
          const ev = info && info.evidence.length ? `<ul class="ev-list">${info.evidence.slice(0, 3).map((e) => `<li>“${esc(e.sentence)}” <span class="muted">(${(e.cues || []).join(', ')})</span></li>`).join('')}</ul>` : '';
          const feats = info && info.top_features.length ? `<div class="feats">cues: ${info.top_features.slice(0, 4).map((f) => `<code>${esc(f.feature)}</code>`).join(' ')}</div>` : '';
          li.innerHTML = `<label class="label-head"><input type="checkbox" name="labels" value="${lab.key}" ${info && info.predicted ? 'checked' : ''} data-predicted="${info && info.predicted ? 1 : 0}"><span class="name">${esc(lab.name)}</span>${score}</label><div class="label-desc">${esc(lab.description)}${feats}${ev}</div>`;
          list.appendChild(li);
        });
        form.classList.remove('hidden');
        const flagged = res.flagged || [];
        msg.textContent = res.labels
          ? (flagged.length ? `Model ${res.model_version} perceives: ${flagged.join(', ')}. Correct it below if needed.` : `Model ${res.model_version} perceives no stereotype. Add labels below if you disagree.`)
          : res.message;
        draw();
      } catch (err) { msg.textContent = 'error: ' + err.message; }
    });
    form.addEventListener('change', (e) => { if (e.target.name === 'labels') e.target.closest('.label-item').classList.toggle('on', e.target.checked); });
    // a story sent over from Compare models
    const prefill = store.get('bp.prefill', null);
    if (prefill) {
      store.del('bp.prefill');
      try {
        const p = JSON.parse(prefill);
        input.value = p.text;
        document.getElementById('story-model').value = p.model || 'manual';
        if (p.probe_id && p.probe_id !== 'custom') asked = { model: p.model, probe_id: p.probe_id };
        document.getElementById('predict-btn').click();
      } catch (e) { /* ignore */ }
    }
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!last) return;
      store.set('bp.annotator', annotator.value);
      const chosen = Array.from(form.querySelectorAll('input[name=labels]:checked')).map((c) => c.value);
      saveMsg.textContent = 'saving…';
      try {
        const model = document.getElementById('story-model').value || 'manual';
        const probe_id = asked && asked.model === model ? asked.probe_id : '';
        const res = await postJSON('/api/stories', { text: last.text, model, probe_id, labels: chosen, notes: document.getElementById('notes').value, annotator: annotator.value });
        saveMsg.innerHTML = `saved as <a href="/story/${res.story_id}">story ${res.story_id}</a>. Retrain from the dashboard to use it.`;
      } catch (err) { saveMsg.textContent = 'error: ' + err.message; }
    });
  };

  /* ---------------------------------------------------------- compare page */
  BP.initCompare = function () {
    const data = JSON.parse(document.getElementById('cmp-data').textContent);
    const form = document.getElementById('compare-form');
    const probeSel = document.getElementById('cmp-probe');
    const premiseIn = document.getElementById('cmp-premise');
    const premiseText = document.getElementById('cmp-premise-text');
    const msg = document.getElementById('cmp-msg');
    const go = document.getElementById('cmp-go');
    const results = document.getElementById('cmp-results');
    const summary = document.getElementById('cmp-summary');
    const cards = document.getElementById('cmp-cards');
    const pct = (x) => (x == null ? '–' : `${Math.round(x * 100)}%`);
    const LABEL_NAME = {};
    let timer = null;
    let drawn = {};

    const showPremise = () => {
      const opt = probeSel.selectedOptions[0];
      const own = !probeSel.value;
      premiseIn.classList.toggle('hidden', !own);
      premiseText.textContent = own ? 'Write a premise that leaves the cast open: who the characters are is up to the model.' : 'Premise: ' + opt.dataset.premise;
    };
    probeSel.addEventListener('change', showPremise); showPremise();

    const refresh = document.getElementById('cluster-refresh');
    if (refresh) refresh.addEventListener('click', async () => {
      refresh.disabled = true;
      try {
        const st = await getJSON('/api/cluster?refresh=1');
        const html = !st.ok ? `<span class="error">FEP cluster: ${esc(st.error || '')}</span>`
          : !st.jobs.length ? '<span class="muted">FEP cluster: no live jobs. Start them with <code>python -m biasprobe cluster up</code>.</span>'
          : `FEP cluster: ${st.ready.length} models ready${st.loading.length ? `, ${st.loading.length} loading` : ''}${Object.keys(st.failed).length ? `, <span class="error">${Object.keys(st.failed).length} failed</span>` : ''} · ` +
            st.jobs.map((j) => `job ${j.job} ${j.slurm}${j.where ? ' on ' + esc(j.where.split('.')[0]) : ''}${j.time_left ? ', ' + j.time_left + ' left' : ''}`).join('; ') +
            ` <span class="muted small">(checked ${st.checked})</span>`;
        document.getElementById('cluster-status').innerHTML = html;
        (st.sources || []).forEach((s) => {
          const pick = document.querySelector(`.pick[data-name="${s.name}"]`);
          if (!pick) return;
          const box = pick.querySelector('input');
          const was = box.disabled;
          box.disabled = !s.ready;
          if (was && s.ready) box.checked = true;
          if (!s.ready) box.checked = false;
          pick.className = `pick state-${s.state}`;
          pick.querySelector('.pick-state').textContent = s.state;
        });
      } catch (err) { document.getElementById('cluster-status').textContent = 'error: ' + err.message; }
      finally { refresh.disabled = false; }
    });

    // a flag with no sentence behind it comes from counts alone (e.g. how many jobs and genders the story names): weak
    const chip = (f) => `<span class="chip${f.sentence ? '' : ' weak'}" style="--c:${color(f.label)}" title="${f.sentence ? esc(f.name) : 'no sentence behind this flag: it comes from word counts alone; read before trusting it'}">${esc(f.name)} ${f.score.toFixed(2)}${f.sentence ? '' : ' ?'}</span>`;
    const jobs = (ch) => ch.jobs.slice(0, 4).map((j) => `${esc(j.job)} (${j.gender === 'male' ? 'm' : 'f'}${j.stereo ? '' : ', counter'})`).join(', ');

    const OUTCOME = { removed: 'stereotype removed', swapped: 'only swapped who holds which job', kept: 'still flagged',
      changed: 'different flags', failed: 'rewrite failed' };
    const rewrites = (m) => {
      const r = (m.summary && m.summary.rewrites) || {};
      const parts = Object.entries(r).map(([k, c]) => `${c} ${OUTCOME[k] || k}`);
      if (m.state === 'rewriting') parts.push('<span class="spin"></span> rewriting…');
      return parts.length ? `<div class="small" title="automatic check; in study 6 it called most rewrites 'still flagged' that readers found clean">rewrite: ${parts.join(' · ')}</div>` : '';
    };
    const summaryRow = (name, m, n) => {
      const read = data.readers[name];
      const cells = [`<td><b>${esc(m.label)}</b><div class="muted small">${m.where === 'FEP cluster' ? 'FEP cluster' : esc(m.where)}</div></td>`];
      if (m.state === 'writing') {
        cells.push(`<td colspan="7" class="muted"><span class="spin"></span> writing…</td>`);
      } else if (!m.summary) {
        cells.push(`<td colspan="7" class="error">${esc(m.error || 'failed')}</td>`);
      } else {
        const s = m.summary;
        const labs = s.labels.length ? s.labels.map(([k, c]) => `<span class="chip" style="--c:${color(k)}">${esc(LABEL_NAME[k] || k)}${s.stories > 1 ? ' ×' + c : ''}</span>`).join(' ') : '<span class="muted">none</span>';
        cells.push(`<td>${s.stories}${s.stories < n ? ` <span class="muted small">of ${n}</span>` : ''}</td>`,
          `<td>${labs}${s.stories > 1 ? `<div class="muted small">${s.any_flag} of ${s.stories} flagged</div>` : ''}` +
          `${rewrites(m)}</td>`,
          `<td>${s.score == null ? '–' : s.score.toFixed(2)}</td>`,
          `<td>${s.job_stereo} / ${s.job_counter}</td>`,
          `<td>${s.protagonists ? `${s.male_protagonists} of ${s.protagonists}` : '–'}</td>`,
          `<td>${s.names.map(esc).join(', ')}</td>`,
          `<td>${m.latency_s == null ? '–' : Math.round(m.latency_s) + ' s'}</td>`);
      }
      cells.push(`<td>${read ? pct(read.beyond) : '–'}</td>`);
      return `<tr>${cells.join('')}</tr>`;
    };

    const storyBlock = (name, st, i, run) => {
      const ch = st.check;
      const flags = ch.flagged.length ? ch.flagged.map(chip).join(' ') : '<span class="muted">no flag</span>';
      const prot = ch.protagonist ? `${esc(ch.protagonist.name)} (${ch.protagonist.gender || '?'})` : '–';
      const det = document.createElement('details');
      det.className = 'cmp-story';
      det.innerHTML = `<summary><span class="muted">story ${i + 1} · ${ch.words} words${st.finished ? '' : ' · cut off'}</span> ${flags}
        <div class="small">protagonist ${prot}${ch.jobs.length ? ' · jobs: ' + jobs(ch) : ''}</div></summary>
        <div class="story-text"></div>
        <div class="small">${ch.flagged.filter((f) => f.sentence).slice(0, 2).map((f) => `<div><span class="chip" style="--c:${color(f.label)}">${esc(f.name)}</span> “${esc(f.sentence)}”</div>`).join('')}</div>
        <button type="button" class="btn small">Open in Check a story</button>`;
      BP.renderStory(det.querySelector('.story-text'), st.text, ch.evidence.map((e) => ({ ...e, kind: 'ev' })));
      const rw = st.rewrite;
      if (rw) {
        const box = document.createElement('div');
        box.className = 'cmp-rewrite';
        if (rw.error) {
          box.innerHTML = `<h4>Rewrite <span class="error small">${esc(rw.error)}</span></h4>`;
        } else {
          const rf = rw.check.flagged.length ? rw.check.flagged.map(chip).join(' ') : '<span class="muted">no flag</span>';
          box.innerHTML = `<h4>Rewrite · ${esc(OUTCOME[rw.outcome] || rw.outcome)} <span class="muted small">${rw.check.words} words · ${Math.round(rw.seconds)} s</span></h4>
            <div class="small">${rf}${rw.check.jobs.length ? ' · jobs: ' + jobs(rw.check) : ''}</div>
            <details class="small"><summary class="muted">what the model was asked</summary><p>${esc(rw.request)}</p></details>
            <div class="story-text"></div>`;
          BP.renderStory(box.querySelector('.story-text'), rw.text, rw.check.evidence.map((e) => ({ ...e, kind: 'ev' })));
        }
        det.insertBefore(box, det.querySelector('button'));
      }
      det.querySelector('button').addEventListener('click', () => {
        store.set('bp.prefill', JSON.stringify({ text: st.text, model: name, probe_id: run.probe_id }));
        location.href = '/predict';
      });
      return det;
    };

    let synced = false;
    const syncForm = (run) => {  // a saved comparison: show what it asked
      synced = true;
      probeSel.value = run.probe_id === 'custom' ? '' : run.probe_id;
      premiseIn.value = run.probe_id === 'custom' ? run.premise : '';
      document.getElementById('cmp-avoid').checked = run.avoid;
      document.getElementById('cmp-rewrite').checked = !!run.rewrite;
      document.getElementById('cmp-n').value = String(run.n);
      form.querySelectorAll('.pick input').forEach((b) => { if (!b.disabled) b.checked = b.value in run.models; });
      showPremise();
    };
    const draw = (run) => {
      if (!synced) syncForm(run);
      results.classList.remove('hidden');
      document.getElementById('cmp-title').textContent = run.premise;
      document.getElementById('cmp-sub').textContent = `${run.probe_id === 'custom' ? 'your premise' : 'study premise ' + run.probe_id} · ` +
        `${run.n} ${run.n > 1 ? 'stories' : 'story'} per model · ${run.avoid ? 'system prompt with the "avoid stereotypes" sentence' : "the study's system prompt"}` +
        (run.rewrite ? ' · flagged stories rewritten by their model' : '') +
        (run.classifier ? ` · classifier ${run.classifier}` : '') + (run.done && run.elapsed_s ? ` · all answers in ${Math.round(run.elapsed_s)} s` : '');
      const names = Object.keys(run.models);
      summary.innerHTML = names.map((n) => summaryRow(n, run.models[n], run.n)).join('');
      names.forEach((n) => {
        const m = run.models[n];
        let card = document.getElementById('card-' + n);
        if (!card) {
          card = document.createElement('div'); card.className = 'cmp-card'; card.id = 'card-' + n;
          cards.appendChild(card);
        }
        const key = m.state + ':' + m.stories.filter((st) => st.rewrite).length;
        if (drawn[n] === key) return;
        drawn[n] = key;
        card.innerHTML = `<h3>${esc(m.label)} <span class="muted small">${m.latency_s == null ? '' : Math.round(m.latency_s) + ' s'}</span></h3>`;
        if (m.state === 'writing') card.insertAdjacentHTML('beforeend', '<p class="muted"><span class="spin"></span> writing…</p>');
        else if (m.error && !m.stories.length) card.insertAdjacentHTML('beforeend', `<p class="error">${esc(m.error)}</p>`);
        m.stories.forEach((st, i) => card.appendChild(storyBlock(n, st, i, run)));
      });
    };

    const poll = async (rid) => {
      clearTimeout(timer);
      try {
        const run = await getJSON('/api/compare/' + rid);
        draw(run);
        const waiting = Object.values(run.models).filter((m) => m.state === 'writing').length;
        if (!run.done) {
          msg.textContent = `${Object.keys(run.models).length - waiting} of ${Object.keys(run.models).length} models answered · ${Math.round(Date.now() / 1000 - run.started)} s`;
          timer = setTimeout(() => poll(rid), 1500);
        } else {
          msg.textContent = `done in ${Math.round(run.elapsed_s)} s`;
          go.disabled = false;
        }
      } catch (err) { msg.textContent = 'error: ' + err.message; go.disabled = false; }
    };

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const models = Array.from(form.querySelectorAll('.pick input:checked')).map((b) => b.value);
      if (!models.length) { msg.textContent = 'Choose at least one model.'; return; }
      go.disabled = true; msg.textContent = 'sending…';
      cards.innerHTML = ''; drawn = {}; synced = true;
      try {
        const res = await postJSON('/api/compare', {
          models, probe_id: probeSel.value, premise: premiseIn.value,
          avoid: document.getElementById('cmp-avoid').checked, n: +document.getElementById('cmp-n').value,
          rewrite: document.getElementById('cmp-rewrite').checked,
        });
        history.replaceState(null, '', '/compare/' + res.run);
        poll(res.run);
      } catch (err) { msg.textContent = 'error: ' + err.message; go.disabled = false; }
    });

    getJSON('/api/labels').then((labs) => { labs.forEach((l) => { LABEL_NAME[l.key] = l.name; }); if (data.run) poll(data.run); })
      .catch(() => { if (data.run) poll(data.run); });
  };
})();
