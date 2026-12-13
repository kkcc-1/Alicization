// Server persona cards in the persona dialog: view what the model receives, edit the card file (YAML), preview,
// save / restore / delete, set the owner's default, copy as a new card. Admin persona card API
// (GET /api/personas[/{id}], POST /api/personas/preview, PUT|DELETE /api/personas/{id}, PUT /api/personas/default).
// The browser-local custom personas (the small form) stay in main.js; this module owns the card / editor views.

const ID_RE = /^[a-z0-9_-]{1,32}$/;
const RESERVED = new Set(['custom', 'default', 'preview']);
export const SOURCE_JA = { builtin: '内置', override: '已修改', user: '自建' };
const CONFIRM_DISCARD = '有还没保存的修改。要放弃这些修改吗？';

export function createPersonaAdmin(ctx) {
  // ctx: { $, el, api, toast, setCatalog(snapshot), getCatalog(), isActive(id), use(id), dialog }
  const { $, el, api, toast } = ctx;
  const st = {
    available: false,     // the server has the owner routes (list items carry `source`)
    writable: false,      // write routes exist (personas.user_dir configured)
    probed: false,
    view: 'list',
    cardId: null,
    cardLang: 'ja',
    details: new Map(),   // id -> GET /api/personas/{id}
    ed: null,             // {id, original, isNew, source, label, lang, preview}
    escTab: false,        // Esc was pressed in the editor: the next Tab leaves the textarea
  };

  // ------------------------------------------------------------ catalog
  // probe: may ask the server whether the cards are writable (only when the dialog is opened, see probeWritable)
  async function refresh({ probe = false } = {}) {
    const r = await api('GET', '/api/personas');
    if (!r.ok || !r.data || !Array.isArray(r.data.items)) return null;
    st.available = r.data.items.some((i) => i && typeof i.source === 'string');
    if (typeof r.data.writable === 'boolean') { st.writable = st.available && r.data.writable; st.probed = true; }
    else if (st.available && !st.probed && probe) await probeWritable();
    ctx.setCatalog(r.data);
    return r.data;
  }
  // No `writable` flag in the listing: ask a write route with an invalid id. The server checks for the user
  // directory before it validates the id, so 404 not_configured = read-only; anything else (400 invalid_id) =
  // writable. Nothing is written either way, but the browser logs the 400 in the console, hence only once and only
  // when the dialog opens. A later write answering 404 not_configured also switches to read-only.
  async function probeWritable() {
    const r = await api('PUT', '/api/personas/default', { id: null });
    st.probed = r.status !== 401;
    st.writable = !(r.status === 404);
  }
  function goReadOnly(message) {
    st.writable = false;
    toast(message || '这台服务器的人格卡是只读的', 'warn', 6000);
    ctx.renderList();
  }
  function item(id) { return (ctx.getCatalog()?.items || []).find((i) => i.id === id) || null; }

  // ------------------------------------------------------------ views
  const views = { list: 'personaListView', form: 'personaForm', card: 'personaCardView', editor: 'personaEditor' };
  function show(name) {
    st.view = name;
    for (const [k, id] of Object.entries(views)) $(id).hidden = k !== name;
    ctx.dialog.classList.toggle('wide', name === 'card' || name === 'editor');
    ctx.dialog.classList.toggle('tall', name === 'editor');
    $('cardsReadonlyNote').hidden = !(st.available && !st.writable);
  }
  function dirty() { return st.view === 'editor' && !!st.ed && $('editorText').value !== st.ed.original; }
  // true when it is fine to leave the editor (nothing unsaved, or the user agreed to drop it)
  function canLeave() {
    if (!dirty()) return true;
    return window.confirm(CONFIRM_DISCARD);
  }
  function leaveEditor() { st.ed = null; st.escTab = false; }

  // buttons of a server card row in the list
  function rowActions(b) {
    if (!st.available) return [];
    const out = [mk('view', '查看', () => openCard(b.id))];
    if (st.writable) out.push(mk('edit', '编辑', () => editCard(b.id)));
    return out;
  }
  function badges(b) {
    const out = [];
    if (b.source && SOURCE_JA[b.source]) { const x = el('span', 'badge src', SOURCE_JA[b.source]); x.dataset.src = b.source; out.push(x); }
    if (b.is_default || b.id === ctx.getCatalog()?.default) out.push(el('span', 'badge def', '默认'));
    return out;
  }
  function mk(cls, text, fn) { const x = el('button', 'mini-btn ' + cls, text); x.type = 'button'; x.addEventListener('click', fn); return x; }

  // ------------------------------------------------------------ card view
  async function loadDetail(id) {
    const r = await api('GET', `/api/personas/${encodeURIComponent(id)}`);
    if (r.ok && r.data) { st.details.set(id, r.data); return r.data; }
    toast(r.message || '读取人格卡失败', 'error', 6000);
    return null;
  }
  async function openCard(id, { fresh = true } = {}) {
    if (st.view === 'editor' && !canLeave()) return;
    leaveEditor();
    let d = !fresh && st.details.get(id);
    if (!d) d = await loadDetail(id);
    if (!d) return;
    st.cardId = id;
    show('card');
    renderCard();
    $('cardBack').focus();
  }
  function renderCard() {
    const d = st.details.get(st.cardId);
    if (!d) return;
    const b = item(d.id) || d;
    $('cardName').textContent = `${d.label || d.id}`;
    $('cardName').title = `id：${d.id}`;
    $('cardBadges').replaceChildren(...badges({ ...b, source: d.source, is_default: b.is_default ?? d.is_default }),
      ...(ctx.isActive(d.id) ? [el('span', 'badge cur', '正在使用')] : []));
    $('cardSummary').textContent = d.summary_zh || d.summary || '';
    const acts = [];
    const use = mk('use', ctx.isActive(d.id) ? '正在使用' : '使用', () => { ctx.use(d.id); renderCard(); });
    use.disabled = ctx.isActive(d.id);
    acts.push(use);
    if (st.writable) {
      const isDef = d.id === ctx.getCatalog()?.default;
      const def = mk('setdef', isDef ? '已是默认' : '设为默认', () => setDefault(d.id));
      def.disabled = isDef;
      acts.push(def, mk('edit', '编辑', () => editCard(d.id)), mk('copy', '复制为新人格', () => copyCard(d.id)));
      if (d.source === 'override') acts.push(mk('restore del', '恢复内置版本', () => removeCard(d.id, d.source)));
      if (d.source === 'user') acts.push(mk('del', '删除', () => removeCard(d.id, d.source)));
    }
    $('cardActs').replaceChildren(...acts);
    renderCardPrompt();
    $('cardYaml').textContent = d.yaml || '';
  }
  function renderCardPrompt() {
    const d = st.details.get(st.cardId);
    const text = (d?.prompt && d.prompt[st.cardLang]) || '';
    $('cardPrompt').textContent = text || '（这个语言没有内容）';
    $('cardPromptCount').textContent = text ? `${text.length} 字` : '';
    setSeg($('cardLang'), st.cardLang);
  }
  function setSeg(group, lang) {
    for (const b of group.querySelectorAll('button[data-lang]')) b.setAttribute('aria-checked', String(b.dataset.lang === lang));
  }
  $('cardLang').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-lang]');
    if (b) { st.cardLang = b.dataset.lang; renderCardPrompt(); }
  });
  wireTabs([$('cardTabPrompt'), $('cardTabYaml')], (tab) => {
    $('cardPanelPrompt').hidden = tab !== $('cardTabPrompt');
    $('cardPanelYaml').hidden = tab !== $('cardTabYaml');
  });
  $('cardBack').addEventListener('click', () => ctx.showList());
  $('cardCopy').addEventListener('click', async () => {
    const d = st.details.get(st.cardId);
    const text = (d?.prompt && d.prompt[st.cardLang]) || '';
    if (await copyText(text)) toast('已复制到剪贴板', 'ok'); else toast('复制失败：浏览器不允许访问剪贴板', 'warn');
  });

  // ------------------------------------------------------------ editor
  async function editCard(id) {
    if (st.view === 'editor' && !canLeave()) return;
    const d = st.details.get(id) || await loadDetail(id);
    if (!d) return;
    openEditor({ id, yaml: d.yaml || '', original: d.yaml || '', isNew: false, source: d.source, label: d.label || id });
  }
  function openEditor({ id, yaml, original, isNew, source, label }) {
    st.ed = { id, original, isNew, source, label, lang: 'ja', preview: null };
    show('editor');
    $('editorTitle').textContent = isNew ? `新人格「${label}」` : `编辑「${label}」`;
    $('editorId').textContent = `id：${id}${isNew ? '（新建，保存后出现在列表里）' : source === 'builtin' ? '（内置；保存后成为「已修改」版本，可以随时恢复）' : ''}`;
    const ta = $('editorText');
    ta.value = yaml;
    ta.readOnly = false;
    $('editorSave').disabled = false;
    $('editorPreviewPane').hidden = true;
    $('editorError').hidden = true;
    $('editorPreview').textContent = '';
    const rm = $('editorRemove');
    rm.hidden = isNew || !(source === 'override' || source === 'user');
    rm.textContent = source === 'override' ? '恢复内置版本' : '删除';
    ta.focus();
    ta.setSelectionRange(0, 0);
    ta.scrollTop = 0;
  }
  // Tab inserts two spaces (undo-able); Esc arms "Tab leaves the editor" instead of closing the dialog.
  $('editorText').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (!st.escTab) { e.preventDefault(); e.stopPropagation(); st.escTab = true; toast('现在按 Tab 可以离开编辑框；再按一次 Esc 关闭对话框', 'info', 2500); }
      return;
    }
    if (e.key === 'Tab' && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey) {
      if (st.escTab) { st.escTab = false; return; }    // let the focus move on
      e.preventDefault();
      const ta = e.target;
      if (!document.execCommand || !document.execCommand('insertText', false, '  ')) ta.setRangeText('  ', ta.selectionStart, ta.selectionEnd, 'end');
      return;
    }
    if (!['Shift', 'Control', 'Alt', 'Meta'].includes(e.key)) st.escTab = false;
  });
  function showPreview(prompt, label) {
    st.ed.preview = prompt || null;
    $('editorPreviewPane').hidden = false;
    $('editorError').hidden = true;
    $('editorPreviewTitle').textContent = label ? `预览 · ${label}` : '预览';
    renderEditorPreview();
  }
  function renderEditorPreview() {
    const text = st.ed?.preview?.[st.ed.lang] || '';
    $('editorPreview').hidden = !st.ed?.preview;
    $('editorPreview').textContent = text || '（这个语言没有内容）';
    setSeg($('editorLang'), st.ed?.lang || 'ja');
  }
  function showEditorError(message) {
    $('editorPreviewPane').hidden = false;
    const box = $('editorError');
    box.replaceChildren(el('span', 'msg', message));
    const m = String(message).match(/第\s*(\d+)\s*行(?:第\s*(\d+)\s*列)?/);
    if (m) {
      const go = mk('goto', `跳到第 ${m[1]} 行`, () => gotoLine(Number(m[1]), Number(m[2] || 1)));
      box.append(go);
    }
    box.hidden = false;
    $('editorPreviewTitle').textContent = '预览';
    if (st.ed) st.ed.preview = null;
    $('editorPreview').hidden = true;
  }
  function gotoLine(line, col) {
    const ta = $('editorText');
    const lines = ta.value.split('\n');
    let off = 0;
    for (let i = 0; i < Math.min(line - 1, lines.length); i++) off += lines[i].length + 1;
    off += Math.max(0, Math.min(col - 1, (lines[line - 1] || '').length));
    ta.focus();
    ta.setSelectionRange(off, off);
    const lh = parseFloat(getComputedStyle(ta).lineHeight) || 18;
    ta.scrollTop = Math.max(0, (line - 4) * lh);
  }
  $('editorLang').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-lang]');
    if (b && st.ed) { st.ed.lang = b.dataset.lang; renderEditorPreview(); }
  });
  async function preview() {
    if (!st.ed) return;
    const btn = $('editorPreviewBtn');
    btn.disabled = true;
    const r = await api('POST', '/api/personas/preview', { yaml: $('editorText').value });
    btn.disabled = false;
    if (!st.ed) return;
    if (r.ok && r.data) showPreview(r.data.prompt, r.data.label);
    else {
      showEditorError(r.message);
      if (r.code === 'unauthorized') toast(r.message, 'error', 8000);
    }
  }
  async function save() {
    if (!st.ed) return;
    const { id } = st.ed;
    const text = $('editorText').value;
    if (st.ed.isNew && item(id)) { showEditorError(`id「${id}」已经有了，请取消后换一个 id`); return; }
    const btn = $('editorSave');
    btn.disabled = true;
    const r = await api('PUT', `/api/personas/${encodeURIComponent(id)}`, { yaml: text });
    btn.disabled = false;
    if (!st.ed) return;
    if (r.ok && r.data) {
      st.details.set(id, r.data);
      st.ed.original = text;
      ctx.onSaved?.(id, r.data);
      toast(`已保存「${r.data.label || id}」 · 修改从下一句回复起生效`, 'ok', 4500);
      await refresh();
      leaveEditor();
      st.cardId = id;
      show('card');
      renderCard();
      $('cardBack').focus();
      return;
    }
    // the text stays in the editor whatever went wrong
    if (r.code === 'unauthorized') { showEditorError(r.message); toast(r.message, 'error', 8000); return; }
    if (r.status === 404 && r.code === 'not_configured') { showEditorError(r.message); btn.disabled = true; goReadOnly(r.message); return; }
    showEditorError(r.message);
    toast(`没有保存：${r.message}`, 'error', 6000);
  }
  $('editorPreviewBtn').addEventListener('click', preview);
  $('editorSave').addEventListener('click', save);
  $('editorCancel').addEventListener('click', () => {
    if (!canLeave()) return;
    const ed = st.ed;
    leaveEditor();
    if (ed && !ed.isNew && st.details.has(ed.id)) { st.cardId = ed.id; show('card'); renderCard(); $('cardBack').focus(); }
    else ctx.showList();
  });
  $('editorRemove').addEventListener('click', () => { if (st.ed) removeCard(st.ed.id, st.ed.source, true); });

  // ------------------------------------------------------------ actions
  async function removeCard(id, source, fromEditor = false) {
    const d = st.details.get(id);
    const name = d?.label || id;
    const q = source === 'override'
      ? `要恢复「${name}」的内置版本吗？你改过的内容会被删掉。`
      : `要删除人格「${name}」（${id}）吗？这一步不能撤销。`;
    if (fromEditor && dirty()) { if (!window.confirm(`${q}\n\n编辑框里还没保存的修改也会丢掉。`)) return; }
    else if (!window.confirm(q)) return;
    const r = await api('DELETE', `/api/personas/${encodeURIComponent(id)}`);
    if (!r.ok) {
      if (r.status === 404 && r.code === 'not_configured') goReadOnly(r.message);
      else toast(r.message, 'error', 6000);
      return;
    }
    st.details.delete(id);
    leaveEditor();
    await refresh();
    if (r.data?.restored_builtin || source === 'override') {
      toast(`已恢复「${name}」的内置版本 · 从下一句回复起生效`, 'ok', 4500);
      await openCard(id);
    } else {
      toast(`已删除「${name}」`, 'ok');
      ctx.showList();
    }
  }
  async function setDefault(id) {
    const r = await api('PUT', '/api/personas/default', { id });
    if (!r.ok) {
      if (r.status === 404 && r.code === 'not_configured') goReadOnly(r.message);
      else toast(r.message, 'error', 6000);
      return;
    }
    if (r.data && Array.isArray(r.data.items)) ctx.setCatalog(r.data); else await refresh();
    const name = item(id)?.label || id;
    toast(`已把「${name}」设为默认 · 以后打开页面、开始新对话都先用它`, 'ok', 5000);
    if (st.view === 'card') renderCard();
  }
  async function copyCard(id) {
    const d = st.details.get(id) || await loadDetail(id);
    if (!d) return;
    const taken = (x) => !!item(x);
    let suggest = `${id}-2`.slice(0, 32);
    for (let n = 3; taken(suggest) && n < 100; n++) suggest = `${id}-${n}`.slice(0, 32);
    let nid = window.prompt('新人格的 id（1–32 个小写字母、数字、- 或 _）', suggest);
    while (nid !== null) {
      nid = nid.trim();
      const why = !ID_RE.test(nid) ? 'id 只能是 1–32 个小写字母、数字、- 或 _'
        : RESERVED.has(nid) ? `「${nid}」是保留字，不能用作 id`
        : taken(nid) ? `id「${nid}」已经有了` : '';
      if (!why) break;
      nid = window.prompt(`${why}。请换一个：`, suggest);
    }
    if (nid === null) return;
    openEditor({ id: nid, yaml: withId(d.yaml || '', id, nid), original: '', isNew: true, source: 'user', label: `${d.label || id} 的副本` });
  }
  // meta.id inside the copied card must match the new id (the server refuses a mismatch)
  function withId(yaml, oldId, newId) {
    const re = new RegExp(`^(\\s+id:\\s*)(["']?)${oldId.replace(/[-]/g, '\\-')}\\2(\\s*(#.*)?)$`, 'm');
    return re.test(yaml) ? yaml.replace(re, `$1$2${newId}$2$3`) : yaml;
  }

  return {
    st, refresh, show, canLeave, rowActions, badges, openCard, editCard, leaveEditor,
    get available() { return st.available; },
    get writable() { return st.writable; },
    rerenderCard() { if (st.view === 'card') renderCard(); },
  };
}

// ARIA tabs: click or arrow keys select; only the selected tab is in the tab order.
export function wireTabs(tabs, onSelect) {
  const select = (t, focus) => {
    for (const x of tabs) { const on = x === t; x.setAttribute('aria-selected', String(on)); x.tabIndex = on ? 0 : -1; }
    if (focus) t.focus();
    onSelect(t);
  };
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t, false));
    t.addEventListener('keydown', (e) => {
      let j = null;
      if (e.key === 'ArrowRight') j = (i + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') j = 0;
      else if (e.key === 'End') j = tabs.length - 1;
      if (j != null) { e.preventDefault(); select(tabs[j], true); }
    });
  });
  return select;
}

export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* fall back */ }
  try {
    const ta = document.createElement('textarea');
    ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
    (document.querySelector('dialog[open]') || document.body).append(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  } catch { return false; }
}
