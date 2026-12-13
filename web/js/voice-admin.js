// voice-admin.js - Self-hosted custom reference voice + transcript upload UI (/api/voices*).
// Read-only / hidden on deployments where tts.custom_dir is not configured.
// All dynamic strings use textContent (never innerHTML) to prevent XSS.

import { t as tr, DEFAULT_UI_LANG, localizeVoiceName } from './i18n.js';

export const VOICE_LANGS = ['ja', 'zh', 'en'];
export const VOICE_LANG_LABEL = { ja: '日语 (JA)', zh: '中文 (ZH)', en: '英文 (EN)' };
export const DEFAULT_VOICE_LIMITS = Object.freeze({
  max_upload_bytes: 10 * 1024 * 1024,
  min_duration_s: 1.0,
  max_duration_s: 30.0,
  max_text_chars: 500,
  max_name_chars: 48,
});

const CTRL_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;
const BIDI_ZW_RE = /[\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]/g;

export function sanitizeVoiceText(raw) {
  return String(raw || '').replace(BIDI_ZW_RE, '').replace(CTRL_RE, ' ').replace(/\s+/g, ' ').trim();
}

export function validateVoiceUpload({ file, text, lang, duration = null, limits = DEFAULT_VOICE_LIMITS } = {}) {
  const lim = { ...DEFAULT_VOICE_LIMITS, ...(limits || {}) };
  const cleanLang = typeof lang === 'string' ? lang.trim().toLowerCase() : '';
  if (!VOICE_LANGS.includes(cleanLang)) {
    return { ok: false, code: 'invalid_lang', message: '请选择有效的语言（日语 / 中文 / 英文）' };
  }
  if (!file || typeof file.size !== 'number' || file.size <= 0) {
    return { ok: false, code: 'missing_audio', message: '请先选择一段参考音频文件（建议 5–12 秒清晰人声）' };
  }
  if (file.size > lim.max_upload_bytes) {
    const mb = Math.round(lim.max_upload_bytes / (1024 * 1024));
    return { ok: false, code: 'file_too_large', message: `音频文件不能超过 ${mb} MB` };
  }
  if (typeof duration === 'number' && Number.isFinite(duration)) {
    if (duration < lim.min_duration_s) {
      return { ok: false, code: 'audio_too_short', message: `音频时长 ${duration.toFixed(1)} 秒过短，至少需要 ${lim.min_duration_s} 秒` };
    }
    if (duration > lim.max_duration_s) {
      return { ok: false, code: 'audio_too_long', message: `音频时长 ${duration.toFixed(1)} 秒过长，请裁剪至 ${lim.max_duration_s} 秒以内` };
    }
  }
  const cleanText = sanitizeVoiceText(text);
  if (!cleanText) {
    return { ok: false, code: 'invalid_text', message: '请填写与参考音频逐字一致的参考文本' };
  }
  if (cleanText.length > lim.max_text_chars) {
    return { ok: false, code: 'text_too_long', message: `参考文本不能超过 ${lim.max_text_chars} 个字符` };
  }
  return { ok: true, lang: cleanLang, text: cleanText };
}

function fmtSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function createVoiceAdmin({ $, el, api, serverHttpBase, toast, dialog, onVoicesUpdated, getUiLang }) {
  const uiLang = () => (typeof getUiLang === 'function' ? getUiLang() : DEFAULT_UI_LANG);
  const L = (k, v) => tr(uiLang(), k, v);
  const langLabelOf = (code) => L(code === 'zh' ? 'voice.tabZh' : code === 'en' ? 'voice.tabEn' : 'voice.tabJa');
  const st = {
    available: false,
    writable: false,
    snap: null,
    lang: 'ja',
    busy: false,
    selectedFile: null,
    selectedDuration: null,
    previewUrl: null,
    activePreviewAudio: null,
    progTimer: null,
    progHideTimer: null,
    progPct: 0,
    progCap: 0,
  };

  function clearProgressTimers() {
    if (st.progTimer) { clearInterval(st.progTimer); st.progTimer = null; }
    if (st.progHideTimer) { clearTimeout(st.progHideTimer); st.progHideTimer = null; }
  }

  function renderProgressBar(pct, label, { state = 'working', hint = null } = {}) {
    const box = $('voiceProgress');
    if (!box) return;
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    st.progPct = clamped;
    box.hidden = false;
    box.dataset.state = state;
    const lbl = $('voiceProgressLabel');
    if (lbl && label != null) lbl.textContent = label;
    const pctEl = $('voiceProgressPct');
    if (pctEl) pctEl.textContent = `${clamped}%`;
    const fill = $('voiceProgressFill');
    if (fill) fill.style.width = `${clamped}%`;
    const track = $('voiceProgressTrack');
    if (track) track.setAttribute('aria-valuenow', String(clamped));
    const hintEl = $('voiceProgressHint');
    if (hintEl) hintEl.textContent = hint != null ? hint : (state === 'working' ? L('voice.progressHint') : '');
  }

  function hideProgressBar() {
    clearProgressTimers();
    st.progPct = 0;
    st.progCap = 0;
    const box = $('voiceProgress');
    if (box) { box.hidden = true; delete box.dataset.state; }
  }

  function startProgressCreep(floorPct, capPct, label) {
    if (st.progHideTimer) { clearTimeout(st.progHideTimer); st.progHideTimer = null; }
    st.progCap = Math.max(st.progCap, capPct);
    const startPct = Math.max(st.progPct, floorPct);
    renderProgressBar(startPct, label, { state: 'working' });
    if (!st.progTimer) {
      st.progTimer = setInterval(() => {
        if (st.progPct < st.progCap) {
          const step = Math.max(0.5, (st.progCap - st.progPct) * 0.08);
          renderProgressBar(Math.min(st.progCap, st.progPct + step), null, { state: 'working' });
        }
      }, 140);
    }
  }

  function finishProgressBar(label, { state = 'done', autoHideMs = 2600 } = {}) {
    clearProgressTimers();
    renderProgressBar(state === 'done' ? 100 : st.progPct, label, { state, hint: '' });
    if (autoHideMs > 0) {
      st.progHideTimer = setTimeout(() => hideProgressBar(), autoHideMs);
    }
  }

  function stageProgressLabel(stage) {
    if (stage === 'queued') return L('voice.progressQueued');
    if (stage === 'encoding') return L('voice.progressEncoding');
    if (stage === 'prefill') return L('voice.progressPrefill');
    if (stage === 'activating') return L('voice.progressActivating');
    return L('voice.preparingBtn');
  }

  function stageProgressCap(stage, serverPct) {
    if (stage === 'queued') return Math.max(serverPct, 40);
    if (stage === 'encoding') return Math.max(serverPct, 62);
    if (stage === 'prefill') return Math.max(serverPct, 90);
    if (stage === 'activating') return Math.max(serverPct, 97);
    return Math.max(serverPct, 90);
  }

  async function runPrepareStream(voiceId, { activate = true, basePct = 15 } = {}) {
    startProgressCreep(basePct, 40, L('voice.progressQueued'));
    const url = serverHttpBase() + `/api/voices/${encodeURIComponent(voiceId)}/prepare`;
    let r;
    try {
      r = await fetch(url, {
        method: 'POST',
        headers: {
          Accept: 'application/x-ndjson, application/json',
          'Content-Type': 'application/json',
          'X-Alicization-Admin': '1',
        },
        credentials: 'same-origin',
        body: JSON.stringify({ activate: Boolean(activate) }),
      });
    } catch (e) {
      return { ok: false, message: `连不上服务器：${e?.message || e}` };
    }
    if (!r.ok) {
      let msg = `服务器返回 ${r.status}`;
      try {
        const j = await r.json();
        msg = j?.error?.message || (typeof j?.error === 'string' ? j.error : msg);
      } catch { /* ignore */ }
      return { ok: false, status: r.status, message: msg };
    }

    let finalEv = null;
    let errEv = null;
    const handleLine = (line) => {
      const s = line.trim();
      if (!s) return;
      let ev;
      try { ev = JSON.parse(s); } catch { return; }
      if (ev.stage === 'error') {
        errEv = ev;
        return;
      }
      if (ev.stage === 'done') {
        finalEv = ev;
        return;
      }
      const srvPct = Number.isFinite(Number(ev.progress)) ? Number(ev.progress) : st.progPct;
      startProgressCreep(Math.max(basePct, srvPct), stageProgressCap(ev.stage, srvPct), stageProgressLabel(ev.stage));
    };

    try {
      if (r.body && typeof r.body.getReader === 'function') {
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        try {
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            let nl;
            while ((nl = buf.indexOf('\n')) >= 0) {
              handleLine(buf.slice(0, nl));
              buf = buf.slice(nl + 1);
            }
          }
          if (buf.trim()) handleLine(buf);
        } catch (e) {
          try { reader.cancel().catch(() => {}); } catch { /* ignore */ }
          throw e;
        }
      } else {
        const txt = await r.text();
        for (const line of txt.split('\n')) handleLine(line);
      }
    } catch (e) {
      return { ok: false, message: `连接中断，参考音频预处理未完成：${e?.message || e}` };
    }

    if (errEv) {
      return { ok: false, message: errEv.error?.message || '参考音频预处理失败' };
    }
    if (!finalEv || !finalEv.ok) {
      return { ok: false, message: '参考音频预处理未正常完成，请重试' };
    }
    return { ok: true, data: finalEv };
  }

  function revokePreviewUrl() {
    if (st.previewUrl) {
      try { URL.revokeObjectURL(st.previewUrl); } catch { /* ignore */ }
      st.previewUrl = null;
    }
  }

  function stopRowPreview() {
    if (st.activePreviewAudio) {
      try { st.activePreviewAudio.pause(); } catch { /* ignore */ }
      st.activePreviewAudio = null;
    }
  }

  function limits() {
    return { ...DEFAULT_VOICE_LIMITS, ...(st.snap?.limits || {}) };
  }

  function clearSelectedFile() {
    st.selectedFile = null;
    st.selectedDuration = null;
    revokePreviewUrl();
    const inp = $('voiceFileInput');
    if (inp) inp.value = '';
    const meta = $('voiceFileMeta');
    if (meta) meta.textContent = L('voice.fileMeta');
    const nameInp = $('voiceNameInput');
    if (nameInp) nameInp.placeholder = L('voice.namePh');
    const audio = $('voicePreviewAudio');
    if (audio) {
      audio.pause();
      audio.removeAttribute('src');
      audio.hidden = true;
    }
  }

  function selectFile(file) {
    revokePreviewUrl();
    st.selectedFile = file || null;
    st.selectedDuration = null;
    const meta = $('voiceFileMeta');
    const audio = $('voicePreviewAudio');
    if (!file) {
      clearSelectedFile();
      return;
    }
    if (meta) meta.textContent = `${file.name || 'audio'} · ${fmtSize(file.size)}`;
    const nameInp = $('voiceNameInput');
    if (nameInp && !nameInp.value.trim() && file.name) {
      nameInp.placeholder = file.name.replace(/\.[^.]+$/, '').slice(0, 28);
    }
    if (audio && typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
      st.previewUrl = URL.createObjectURL(file);
      audio.src = st.previewUrl;
      audio.hidden = false;
      audio.onloadedmetadata = () => {
        if (Number.isFinite(audio.duration)) {
          st.selectedDuration = audio.duration;
          if (meta) meta.textContent = `${file.name || 'audio'} · ${audio.duration.toFixed(1)} s · ${fmtSize(file.size)}`;
        }
      };
    }
  }

  function updateCharCount() {
    const ta = $('voiceTextInput');
    const counter = $('voiceTextCount');
    if (!ta || !counter) return;
    const lim = limits();
    const n = sanitizeVoiceText(ta.value).length;
    counter.textContent = `${n} / ${lim.max_text_chars} ${L('voice.charUnit')}`;
  }

  function applySnapshot(snap) {
    if (!snap || typeof snap !== 'object') return;
    st.available = true;
    st.writable = Boolean(snap.writable);
    st.snap = snap;
    if (typeof onVoicesUpdated === 'function') onVoicesUpdated(snap);
    render();
  }

  function setError(msg) {
    const box = $('voiceFormError');
    if (!box) return;
    box.textContent = msg || '';
    box.hidden = !msg;
  }

  function render() {
    const snap = st.snap;
    const tabs = $('voiceLangTabs');
    if (tabs) {
      for (const b of tabs.querySelectorAll('button[data-lang]')) {
        const active = b.dataset.lang === st.lang;
        b.setAttribute('aria-selected', String(active));
        b.tabIndex = active ? 0 : -1;
      }
    }

    const readonlyNote = $('voiceReadonlyNote');
    const form = $('voiceUploadForm');
    if (readonlyNote) readonlyNote.hidden = !snap || st.writable;
    const multiUnsupported = snap && snap.multilingual_voice === false && st.lang !== 'ja';
    if (form) form.hidden = !st.writable || Boolean(multiUnsupported);
    const multiNote = $('voiceMultiNote');
    if (multiNote) multiNote.hidden = !multiUnsupported;

    const activeBar = $('voiceActiveBar');
    if (activeBar) {
      activeBar.replaceChildren();
      const langLabel = langLabelOf(st.lang);
      const activeId = snap?.active?.[st.lang] || null;
      const activeItem = activeId ? (snap?.items || []).find((x) => x.id === activeId) : null;
      const info = el('span', 'voice-active-info');
      const defName = localizeVoiceName(snap?.default_voice_name || 'Default Voice', uiLang());
      info.append(
        el('span', 'k', L('voice.currentLabel', { lang: langLabel })),
        el('strong', 'v', activeItem ? `${activeItem.name} ${L('voice.badgeCustom')}` : `${defName} ${L('voice.badgeDefault')}`),
      );
      activeBar.append(info);
      if (activeItem && st.writable) {
        const resetBtn = el('button', 'mini-btn', L('voice.restoreDefault'));
        resetBtn.type = 'button';
        resetBtn.disabled = st.busy;
        resetBtn.addEventListener('click', () => activateVoice(st.lang, null));
        activeBar.append(resetBtn);
      }
    }

    const listEl = $('voiceList');
    const emptyEl = $('voiceEmpty');
    if (!listEl) return;
    const items = (snap?.items || []).filter((x) => x && x.lang === st.lang);
    if (emptyEl) {
      emptyEl.hidden = items.length > 0;
      emptyEl.textContent = st.writable ? L('voice.empty') : L('voice.readonlyNote');
    }
    listEl.replaceChildren(...items.map((item) => {
      const row = el('div', 'persona-row voice-row' + (item.active ? ' active' : ''));
      const body = el('div', 'body');
      const head = el('span', 'head');
      head.append(el('span', 'name', item.name || item.id));
      const badges = el('span', 'badges');
      badges.append(el('span', 'badge local', `${Number(item.duration_s || 0).toFixed(1)} s`));
      if (item.sample_rate) badges.append(el('span', 'badge', `${Math.round(item.sample_rate / 100) / 10} kHz`));
      if (item.active) badges.append(el('span', 'badge override', L('voice.btnActive')));
      head.append(badges);
      body.append(head);
      body.append(el('span', 'sub voice-ref-text', item.text || ''));
      row.append(body);

      const acts = el('div', 'acts');
      const playBtn = el('button', 'mini-btn', L('voice.btnPreview'));
      playBtn.type = 'button';
      playBtn.addEventListener('click', () => {
        const audioUrl = serverHttpBase() + (item.audio_url || `/api/voices/${encodeURIComponent(item.id)}/audio`);
        if (st.activePreviewAudio && st.activePreviewAudio.dataset.vid === item.id && !st.activePreviewAudio.paused) {
          stopRowPreview();
          playBtn.textContent = L('voice.btnPreview');
          return;
        }
        stopRowPreview();
        const a = new Audio(audioUrl);
        a.dataset.vid = item.id;
        st.activePreviewAudio = a;
        playBtn.textContent = L('voice.btnStop');
        const resetLabel = () => { if (st.activePreviewAudio === a) st.activePreviewAudio = null; playBtn.textContent = L('voice.btnPreview'); };
        a.addEventListener('ended', resetLabel, { once: true });
        a.addEventListener('pause', resetLabel, { once: true });
        a.addEventListener('error', () => { resetLabel(); toast('无法播放试听音频', 'error'); }, { once: true });
        a.play().catch(() => { resetLabel(); toast('浏览器阻止了试听播放', 'warn'); });
      });
      acts.append(playBtn);

      if (st.writable) {
        const useBtn = el('button', 'mini-btn use', item.active ? L('voice.btnActive') : L('voice.btnUse'));
        useBtn.type = 'button';
        useBtn.disabled = Boolean(item.active) || st.busy;
        useBtn.addEventListener('click', () => activateVoice(item.lang, item.id, item.name));
        acts.append(useBtn);

        const delBtn = el('button', 'mini-btn del', L('voice.btnDelete'));
        delBtn.type = 'button';
        delBtn.disabled = st.busy;
        delBtn.addEventListener('click', () => deleteVoice(item));
        acts.append(delBtn);
      }
      row.append(acts);
      return row;
    }));
    updateCharCount();
  }

  async function refresh({ quiet = false } = {}) {
    const r = await api('GET', '/api/voices');
    if (r.ok && r.data) {
      applySnapshot(r.data);
      return r.data;
    }
    if (!quiet && r.status !== 404) {
      toast(r.message || '读取自定义音色列表失败', 'error');
    }
    return null;
  }

  async function activateVoice(lang, voiceId, voiceName = '') {
    if (st.busy) return;
    st.busy = true;
    setError('');
    render();
    try {
      if (voiceId) {
        const prep = await runPrepareStream(voiceId, { activate: true, basePct: 12 });
        if (!prep.ok) {
          finishProgressBar(prep.message || '切换音色失败', { state: 'error', autoHideMs: 4000 });
          setError(prep.message || '切换音色失败');
          toast(prep.message || '切换音色失败', 'error', 5000);
          return;
        }
        if (prep.data?.snapshot) applySnapshot(prep.data.snapshot);
        else await refresh({ quiet: true });
        const label = voiceName || (st.snap?.items || []).find((x) => x.id === voiceId)?.name || voiceId;
        finishProgressBar(L('voice.progressDone', { name: label }), { state: 'done', autoHideMs: 2800 });
        toast(L('voice.switchedToast', { name: label }), 'ok', 4500);
        return;
      }
      const r = await api('PUT', '/api/voices/active', { lang, voice_id: null });
      if (!r.ok) {
        setError(r.message || '切换音色失败');
        toast(r.message || '切换音色失败', 'error');
        return;
      }
      applySnapshot(r.data);
      toast(L('voice.restoredToast', { lang: langLabelOf(lang) }), 'ok');
    } finally {
      st.busy = false;
      render();
    }
  }

  async function deleteVoice(item) {
    if (st.busy || !confirm(`确定删除自定义音色「${item.name}」吗？`)) return;
    st.busy = true;
    setError('');
    stopRowPreview();
    render();
    try {
      const r = await api('DELETE', `/api/voices/${encodeURIComponent(item.id)}`);
      if (!r.ok) {
        setError(r.message || '删除音色失败');
        toast(r.message || '删除音色失败', 'error');
        return;
      }
      if (r.data?.snapshot) applySnapshot(r.data.snapshot);
      else await refresh({ quiet: true });
      toast(`已删除音色「${item.name}」`, 'ok');
    } finally {
      st.busy = false;
      render();
    }
  }

  async function submitUpload(e) {
    e.preventDefault();
    if (st.busy || !st.writable) return;
    setError('');
    const textVal = $('voiceTextInput')?.value || '';
    const nameVal = $('voiceNameInput')?.value || '';
    const activateNow = $('voiceActivateNow')?.checked !== false;
    const check = validateVoiceUpload({
      file: st.selectedFile,
      text: textVal,
      lang: st.lang,
      duration: st.selectedDuration,
      limits: limits(),
    });
    if (!check.ok) {
      setError(check.message);
      return;
    }

    const fd = new FormData();
    fd.append('audio', st.selectedFile, st.selectedFile.name || 'voice.wav');
    fd.append('lang', check.lang);
    fd.append('text', check.text);
    if (nameVal.trim()) fd.append('name', nameVal.trim());
    // Upload without switching yet; switch automatically only after TTS reference precomputation finishes.
    fd.append('activate', 'false');

    st.busy = true;
    const btn = $('voiceUploadBtn');
    if (btn) { btn.disabled = true; btn.textContent = L('voice.preparingBtn'); }
    startProgressCreep(8, 28, L('voice.progressUpload'));
    render();
    try {
      const r = await api('POST', '/api/voices', fd);
      if (!r.ok) {
        finishProgressBar(r.message || '上传失败', { state: 'error', autoHideMs: 4000 });
        setError(r.message || '上传失败');
        toast(r.message || '上传失败', 'error', 5000);
        return;
      }
      const item = r.data?.item;
      const label = item?.name || 'Custom Voice';
      clearSelectedFile();
      if ($('voiceNameInput')) $('voiceNameInput').value = '';
      if ($('voiceTextInput')) $('voiceTextInput').value = '';
      updateCharCount();

      if (item?.id) {
        const prep = await runPrepareStream(item.id, { activate: activateNow, basePct: 30 });
        if (!prep.ok) {
          if (r.data?.snapshot) applySnapshot(r.data.snapshot);
          finishProgressBar(prep.message || '参考音频预处理失败', { state: 'error', autoHideMs: 4500 });
          setError(prep.message || '参考音频预处理失败');
          toast(prep.message || '参考音频预处理失败', 'error', 5000);
          return;
        }
        if (prep.data?.snapshot) applySnapshot(prep.data.snapshot);
        else await refresh({ quiet: true });
      } else if (r.data?.snapshot) {
        applySnapshot(r.data.snapshot);
      }
      finishProgressBar(
        activateNow ? L('voice.progressDone', { name: label }) : L('voice.progressDoneSaved', { name: label }),
        { state: 'done', autoHideMs: 3200 },
      );
      toast(
        activateNow ? L('voice.switchedToast', { name: label }) : L('voice.savedToast', { name: label }),
        'ok',
        4500,
      );
    } finally {
      st.busy = false;
      if (btn) { btn.disabled = false; btn.textContent = L('voice.uploadBtn'); }
      render();
    }
  }

  function open(initialLang) {
    if (initialLang && VOICE_LANGS.includes(initialLang)) st.lang = initialLang;
    setError('');
    render();
    if (dialog && !dialog.open) dialog.showModal();
    refresh({ quiet: false });
  }

  function close() {
    stopRowPreview();
    if (!st.busy) hideProgressBar();
    if (dialog?.open) dialog.close();
  }

  // Event bindings
  $('voiceClose')?.addEventListener('click', close);
  dialog?.addEventListener('click', (e) => { if (e.target === dialog) close(); });
  dialog?.addEventListener('close', () => { stopRowPreview(); });
  $('voiceLangTabs')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-lang]');
    if (!btn || !VOICE_LANGS.includes(btn.dataset.lang)) return;
    st.lang = btn.dataset.lang;
    setError('');
    render();
  });
  $('voiceFileInput')?.addEventListener('change', (e) => {
    setError('');
    selectFile(e.target.files?.[0] || null);
  });
  const dropZone = $('voiceDropZone');
  if (dropZone) {
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      const f = e.dataTransfer?.files?.[0];
      if (f) { setError(''); selectFile(f); }
    });
  }
  $('voiceTextInput')?.addEventListener('input', updateCharCount);
  $('voiceUploadForm')?.addEventListener('submit', submitUpload);

  function refreshI18n() {
    if (!st.selectedFile) {
      const meta = $('voiceFileMeta');
      if (meta) meta.textContent = L('voice.fileMeta');
    }
    updateCharCount();
    render();
  }

  return {
    st,
    get available() { return st.available; },
    get writable() { return st.writable; },
    refresh,
    refreshI18n,
    open,
    close,
  };
}
