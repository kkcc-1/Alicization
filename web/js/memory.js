// Long-term memory dialog: what the assistant remembers about a user library (agent harness), with add / edit /
// delete. Contract: (GET /api/memory/users, GET /api/memory?user_id=,
// POST|PATCH|DELETE /api/memory/facts[/{id}], /api/memory/near_items[/{id}], DELETE /api/memory/episodes/{id}).
// Everything stored here is user data: it is rendered with textContent only.
import { shortId, fmtDate } from './api.js';
import { wireTabs } from './persona-admin.js';

export const KEY_JA = { name: '名字', address: '称呼', occupation: '职业', residence: '住处', family: '家人', pets: '宠物',
  likes: '喜欢', dislikes: '不喜欢', routines: '习惯', interests: '兴趣', goals: '目标', health: '健康', care: '需要留意', other: '其他' };
const KEY_ORDER = Object.keys(KEY_JA);
const STATUS_JA = { upcoming: '即将到来', ongoing: '进行中' };
// speaker (desk-admin-api §3.3): user-explicit = she was told to remember it, user = learned when a conversation
// was consolidated, user-web = typed in on this page
function speakerJa(s) {
  if (s === 'user-explicit') return '你亲口说的';
  if (s === 'user-web') return '网页添加';
  return '对话中整理';
}

export function createMemoryUi(ctx) {
  // ctx: { $, el, api, toast, getUserId(), setUserId(id), sessionOpen() }
  const { $, el, api, toast } = ctx;
  const st = { available: null, users: [], viewing: null, data: null, tab: 'facts', loading: false, error: null, editing: null };
  const dlg = $('memoryDlg');

  async function probe() {
    const r = await api('GET', '/api/memory/users');
    st.available = !(r.status === 404);
    if (r.ok && Array.isArray(r.data?.items)) st.users = r.data.items;
    $('memoryChip').hidden = !st.available;
    return st.available;
  }

  // ------------------------------------------------------------ library header + picker
  // Every page load uses a new library unless one is chosen here (web/js/memory-id.js). The list puts this load's
  // library, the one used last time and the others this browser used first; libraries of other browsers follow in
  // the server's newest-first order; empty ones of other browsers are folded away (each visit that said something
  // leaves one).
  const memId = ctx.memId || null;
  let showEmpty = false;
  function lastId() {
    const id = memId?.lastId();
    return id && st.users.some((u) => u.user_id === id) ? id : null;   // nothing to continue if the server has no such library
  }
  function renderLibs() {
    const own = ctx.getUserId() || '';
    $('memOwnId').textContent = own ? shortId(own) : '（服务器默认）';
    $('memOwnId').title = own;
    $('memOwnMode').textContent = memId ? `（${memId.modeLabel}）` : '';
    const last = lastId();
    $('memResume').hidden = !last;
    if (last) $('memResume').title = `上次用的记忆库：${last}`;
    const hist = memId ? memId.history().map((x) => x.id) : [];
    const users = [...st.users];
    if (own && !users.some((u) => u.user_id === own)) users.push({ user_id: own, facts: 0, near_items: 0, episodes: 0, last_active: null });
    const empty = (u) => !(u.facts || u.near_items || u.episodes);
    const rank = (u) => {
      if (u.user_id === own) return 0;
      if (u.user_id === last) return 1;
      const h = hist.indexOf(u.user_id);
      if (h >= 0) return 2 + h / 100;
      return empty(u) ? 4 : 3;
    };
    users.sort((x, y) => rank(x) - rank(y));   // stable: the server's newest-first order otherwise
    const folded = users.filter((u) => rank(u) === 4 && u.user_id !== st.viewing);
    const shown = showEmpty ? users : users.filter((u) => !folded.includes(u));
    $('memLibCount').textContent = `（${users.length}）`;
    const rows = shown.map((u) => {
      const li = el('li', 'lib-row' + (empty(u) ? ' empty' : '') + (u.user_id === st.viewing ? ' current' : ''));
      const b = el('button', 'lib-btn');
      b.type = 'button';
      b.title = u.user_id;
      b.dataset.uid = u.user_id;
      if (u.user_id === st.viewing) b.setAttribute('aria-current', 'true');
      const id = el('code', 'lib-id', shortId(u.user_id));
      const counts = el('span', 'lib-counts', empty(u) ? '空' : `事实 ${u.facts || 0} · 事项 ${u.near_items || 0} · 摘要 ${u.episodes || 0}`);
      const when = el('span', 'lib-when', u.last_active ? `最近 ${fmtDate(u.last_active)}` : '');
      b.append(id, counts, when);
      if (u.user_id === own) b.append(el('span', 'badge cur', '这次在用'));
      else if (u.user_id === last) b.append(el('span', 'badge last', '上次用的'));
      else if (hist.includes(u.user_id)) b.append(el('span', 'badge local', '这个浏览器用过'));
      b.addEventListener('click', () => { $('memLibPick').open = false; view(u.user_id); });
      li.append(b);
      return li;
    });
    if (folded.length) {
      const li = el('li', 'lib-row lib-more-row');
      const b = el('button', 'lib-more', showEmpty ? '收起空的记忆库' : `还有 ${folded.length} 个空的记忆库（别的浏览器或别的访问留下的）`);
      b.type = 'button';
      b.id = 'memLibMore';
      b.addEventListener('click', () => { showEmpty = !showEmpty; renderLibs(); });
      li.append(b);
      rows.push(li);
    }
    $('memLibList').replaceChildren(...rows);
    const other = !!st.viewing && st.viewing !== own;
    $('memViewing').hidden = !other;
    if (other) { $('memViewId').textContent = shortId(st.viewing); $('memViewId').title = st.viewing; }
  }
  async function refreshUsers() {
    const r = await api('GET', '/api/memory/users');
    if (r.ok && Array.isArray(r.data?.items)) st.users = r.data.items;
    renderLibs();
  }
  function adopt(id) {
    if (!id || !window.confirm(`这次改用记忆库 ${id} 吗？\n从下一次开始对话起，她会按这个记忆库认你。只管这次打开页面，刷新或下次进来还是新的记忆。`)) return false;
    if (!ctx.setUserId(id)) { toast('这个记忆库的 id 不合法', 'error'); return false; }
    const note = ctx.sessionOpen() ? '已改用这个记忆库。当前这次对话仍用原来的记忆库，结束对话后重新开始即生效。' : '已改用这个记忆库，下次开始对话时生效。';
    $('memAdoptNote').textContent = note;
    $('memAdoptNote').hidden = false;
    toast(note, 'ok', 5000);
    renderLibs();
    return true;
  }
  $('memAdopt').addEventListener('click', () => adopt(st.viewing));
  $('memResume').addEventListener('click', () => { const id = lastId(); if (adopt(id)) view(id); });
  $('memBackOwn').addEventListener('click', () => view(ctx.getUserId()));

  // ------------------------------------------------------------ loading
  async function view(uid) {
    if (st.editing && !window.confirm('正在编辑的内容还没保存，要放弃吗？')) return;
    st.editing = null;
    st.viewing = uid || ctx.getUserId();
    st.data = null; st.error = null; st.loading = true;
    renderLibs(); render();
    const r = await api('GET', `/api/memory?user_id=${encodeURIComponent(st.viewing || '')}`);
    if (uid && st.viewing !== uid) return;   // another library was picked meanwhile
    st.loading = false;
    if (r.ok && r.data) st.data = normalize(r.data);
    else {
      st.error = r.message || '读取失败';
      toast(`读取记忆失败：${st.error}`, 'error', 6000);
    }
    render();
  }
  function normalize(d) {
    return { facts: Array.isArray(d.facts) ? d.facts : [], near_items: Array.isArray(d.near_items) ? d.near_items : [],
             episodes: Array.isArray(d.episodes) ? d.episodes : [], keys: Array.isArray(d.keys) && d.keys.length ? d.keys : KEY_ORDER };
  }
  async function open() {
    $('memAdoptNote').hidden = true;
    if (!dlg.open) dlg.showModal();
    refreshUsers();
    await view(st.viewing || ctx.getUserId());
  }

  // ------------------------------------------------------------ rendering
  const tabs = [$('memTabFacts'), $('memTabNear'), $('memTabEpisodes')];
  const selectTab = wireTabs(tabs, (t) => {
    if (st.editing && st.tab !== t.dataset.tab && !window.confirm('正在编辑的内容还没保存，要放弃吗？')) { selectTab(tabs.find((x) => x.dataset.tab === st.tab)); return; }
    if (st.tab !== t.dataset.tab) st.editing = null;
    st.tab = t.dataset.tab;
    $('memPanel').setAttribute('aria-labelledby', t.id);
    render();
  });
  function counts() {
    const d = st.data;
    $('memTabFacts').querySelector('.n').textContent = d ? String(d.facts.length) : '';
    $('memTabNear').querySelector('.n').textContent = d ? String(d.near_items.length) : '';
    $('memTabEpisodes').querySelector('.n').textContent = d ? String(d.episodes.length) : '';
  }
  function render() {
    counts();
    const p = $('memPanel');
    if (st.loading) { p.replaceChildren(el('p', 'mem-loading', '正在读取…')); return; }
    if (st.error) {
      const retry = btn('retry', '重试', () => view(st.viewing));
      const box = el('div', 'mem-error');
      box.setAttribute('role', 'alert');
      box.append(el('span', null, `读取失败：${st.error}`), retry);
      p.replaceChildren(box);
      return;
    }
    if (!st.data) { p.replaceChildren(); return; }
    if (st.tab === 'facts') p.replaceChildren(...renderFacts());
    else if (st.tab === 'near') p.replaceChildren(...renderNear());
    else p.replaceChildren(...renderEpisodes());
  }
  function btn(cls, text, fn) { const b = el('button', 'mini-btn ' + cls, text); b.type = 'button'; b.addEventListener('click', fn); return b; }
  function keySelect(value, keys, label) {
    const s = el('select', 'key-sel');
    s.setAttribute('aria-label', label);
    for (const k of keys) { const o = el('option', null, KEY_JA[k] || k); o.value = k; s.append(o); }
    s.value = value && keys.includes(value) ? value : 'other';
    return s;
  }
  function textInput(value, label, placeholder) {
    const i = el('input', 'mem-text');
    i.type = 'text'; i.maxLength = 500; i.value = value || ''; i.placeholder = placeholder || '';
    i.setAttribute('aria-label', label);
    return i;
  }
  function emptyNote(text) { return el('p', 'mem-empty', text); }
  const isOwnEmpty = () => !st.data.facts.length && !st.data.near_items.length && !st.data.episodes.length;

  // facts: grouped by key in the server's key order (unknown keys after, as they are)
  function renderFacts() {
    const d = st.data;
    const out = [];
    const add = el('form', 'mem-add');
    const sel = keySelect('other', d.keys, '分类');
    const inp = textInput('', '要她记住的事', '例：我在东京工作，周末喜欢爬山');
    const go = el('button', 'mini-btn primary', '添加'); go.type = 'submit';
    add.append(sel, inp, go);
    add.addEventListener('submit', (e) => { e.preventDefault(); addFact(inp, sel, go); });
    out.push(add);
    if (!d.facts.length) {
      out.push(emptyNote(isOwnEmpty() ? '这个记忆库还是空的。和她聊聊天，她会慢慢记住关于你的事；也可以在上面直接添加。' : '还没有关于你的事实。'));
      return out;
    }
    const keys = [...d.keys, ...new Set(d.facts.map((f) => f.key).filter((k) => !d.keys.includes(k)))];
    for (const k of keys) {
      const rows = d.facts.filter((f) => f.key === k);
      if (!rows.length) continue;
      const g = el('section', 'mem-group');
      g.dataset.key = k;
      g.append(el('h4', null, KEY_JA[k] || k));
      const ul = el('ul', 'mem-list');
      for (const f of rows) ul.append(st.editing?.kind === 'fact' && st.editing.id === f.id ? factEditor(f) : factRow(f));
      g.append(ul);
      out.push(g);
    }
    return out;
  }
  function factRow(f) {
    const li = el('li', 'mem-row');
    li.dataset.id = String(f.id);
    const body = el('div', 'body');
    body.append(el('span', 'text', f.text));
    body.append(el('span', 'meta', `来源：${speakerJa(f.speaker)}${f.updated_at || f.created_at ? ' · ' + fmtDate(f.updated_at || f.created_at) : ''}`));
    const acts = el('div', 'acts');
    acts.append(btn('edit', '编辑', () => startEdit('fact', f.id)), btn('del', '删除', () => removeItem('facts', f, f.text)));
    li.append(body, acts);
    return li;
  }
  function factEditor(f) {
    const li = el('li', 'mem-row editing');
    li.dataset.id = String(f.id);
    const form = el('form', 'mem-edit');
    const inp = textInput(f.text, '内容');
    const sel = keySelect(f.key, st.data.keys.includes(f.key) ? st.data.keys : [...st.data.keys, f.key], '分类');
    const save = el('button', 'mini-btn primary', '保存'); save.type = 'submit';
    form.append(sel, inp, btn('cancel', '取消', cancelEdit), save);
    form.addEventListener('submit', (e) => { e.preventDefault(); editFact(f, inp, sel, save); });
    li.append(form);
    queueMicrotask(() => inp.focus());
    return li;
  }

  // near-term items
  function nearFields(item, label) {
    const inp = textInput(item?.text || '', `${label}：内容`, '例：下周三去看牙医');
    const date = el('input', 'mem-date');
    date.type = 'date'; date.value = item?.event_date || '';
    date.setAttribute('aria-label', `${label}：日期（可以不填）`);
    const status = el('select', 'status-sel');
    status.setAttribute('aria-label', `${label}：状态`);
    for (const [v, t] of Object.entries(STATUS_JA)) { const o = el('option', null, t); o.value = v; status.append(o); }
    status.value = item?.status || 'upcoming';
    return { inp, date, status };
  }
  function renderNear() {
    const d = st.data;
    const out = [];
    const add = el('form', 'mem-add');
    const f = nearFields(null, '新事项');
    const go = el('button', 'mini-btn primary', '添加'); go.type = 'submit';
    add.append(f.inp, f.date, f.status, go);
    add.addEventListener('submit', (e) => { e.preventDefault(); addNear(f, go); });
    out.push(add);
    if (!d.near_items.length) { out.push(emptyNote('没有近期事项。她会记下你提到的安排（比如「下周要出差」），过了日期会自己忘掉。')); return out; }
    const ul = el('ul', 'mem-list');
    for (const n of d.near_items) ul.append(st.editing?.kind === 'near' && st.editing.id === n.id ? nearEditor(n) : nearRow(n));
    out.push(ul);
    return out;
  }
  function nearRow(n) {
    const li = el('li', 'mem-row');
    li.dataset.id = String(n.id);
    const body = el('div', 'body');
    body.append(el('span', 'text', n.text));
    const bits = [n.event_date ? `日期 ${n.event_date}` : '没有日期', STATUS_JA[n.status] || n.status || ''];
    if (n.expires) bits.push(`到 ${n.expires} 为止`);
    body.append(el('span', 'meta', bits.filter(Boolean).join(' · ')));
    const acts = el('div', 'acts');
    acts.append(btn('edit', '编辑', () => startEdit('near', n.id)), btn('del', '删除', () => removeItem('near_items', n, n.text)));
    li.append(body, acts);
    return li;
  }
  function nearEditor(n) {
    const li = el('li', 'mem-row editing');
    li.dataset.id = String(n.id);
    const form = el('form', 'mem-edit');
    const f = nearFields(n, '编辑事项');
    const save = el('button', 'mini-btn primary', '保存'); save.type = 'submit';
    form.append(f.inp, f.date, f.status, btn('cancel', '取消', cancelEdit), save);
    form.addEventListener('submit', (e) => { e.preventDefault(); editNear(n, f, save); });
    li.append(form);
    queueMicrotask(() => f.inp.focus());
    return li;
  }

  function renderEpisodes() {
    const d = st.data;
    if (!d.episodes.length) return [emptyNote('还没有会话摘要。每次对话结束后，她会把聊过的内容整理成一段摘要。')];
    const ul = el('ul', 'mem-list');
    for (const e of d.episodes) {
      const li = el('li', 'mem-row');
      li.dataset.id = String(e.id);
      const body = el('div', 'body');
      body.append(el('span', 'meta date', fmtDate(e.started_at || e.date) || '日期不明'), el('span', 'text', e.summary || ''));
      const acts = el('div', 'acts');
      acts.append(btn('del', '删除', () => removeItem('episodes', e, e.summary || '')));
      li.append(body, acts);
      ul.append(li);
    }
    return [ul];
  }

  // ------------------------------------------------------------ edits (the list follows the server's answer)
  function startEdit(kind, id) {
    if (st.editing && !(st.editing.kind === kind && st.editing.id === id) && !window.confirm('正在编辑的内容还没保存，要放弃吗？')) return;
    st.editing = { kind, id }; render();
  }
  function cancelEdit() { st.editing = null; render(); }
  function fail(r, what) {
    const msg = r.code === 'rejected' ? `没有保存：${r.message}` : `${what}失败：${r.message}`;
    toast(msg, 'error', r.code === 'unauthorized' ? 8000 : 6000);
    if (r.status === 404 && r.code === 'not_configured') { st.available = false; $('memoryChip').hidden = true; }
  }
  function bumpUser() {
    const u = st.users.find((x) => x.user_id === st.viewing);
    const d = st.data;
    if (u) Object.assign(u, { facts: d.facts.length, near_items: d.near_items.length, episodes: d.episodes.length });
    else st.users.unshift({ user_id: st.viewing, facts: d.facts.length, near_items: d.near_items.length, episodes: d.episodes.length, last_active: null });
    renderLibs();
  }
  function applyItem(list, res) {
    const gone = new Set([...(res.replaced || [])]);
    const item = stripFlags(res);
    const kept = list.filter((x) => !gone.has(x.id) && x.id !== item.id);
    return [item, ...kept];
  }
  function stripFlags(res) {
    const { duplicate, replaced, unchanged, sessions_refreshed, changed, ...item } = res;   // eslint-disable-line no-unused-vars
    return item;
  }
  const uidBody = (extra) => ({ user_id: st.viewing, ...extra });

  async function addFact(inp, sel, go) {
    const text = inp.value.trim();
    if (!text) { inp.focus(); return; }
    go.disabled = true;
    const r = await api('POST', '/api/memory/facts', uidBody({ text, key: sel.value }));
    go.disabled = false;
    if (!r.ok) { fail(r, '添加'); return; }
    if (r.data.duplicate) toast('已经有一条一样的了', 'info');
    else toast(r.data.replaced?.length ? '已添加（替换了旧的同类事实）' : '已添加 · 从下一句回复起生效', 'ok');
    st.data.facts = applyItem(st.data.facts, r.data);
    render(); bumpUser();
    $('memPanel').querySelector('.mem-add .mem-text')?.focus();
  }
  async function editFact(f, inp, sel, save) {
    const text = inp.value.trim();
    if (!text) { inp.focus(); return; }
    const body = uidBody({});
    if (text !== f.text) body.text = text;
    if (sel.value !== f.key) body.key = sel.value;
    if (!('text' in body) && !('key' in body)) { cancelEdit(); return; }
    save.disabled = true;
    const r = await api('PATCH', `/api/memory/facts/${encodeURIComponent(f.id)}`, body);
    save.disabled = false;
    if (!r.ok) { fail(r, '保存'); return; }   // the editor stays open with the text
    st.editing = null;
    st.data.facts = applyItem(st.data.facts.filter((x) => x.id !== f.id), r.data);
    toast(r.data.unchanged ? '没有变化' : '已保存 · 从下一句回复起生效', r.data.unchanged ? 'info' : 'ok');
    render(); bumpUser();
  }
  async function addNear(f, go) {
    const text = f.inp.value.trim();
    if (!text) { f.inp.focus(); return; }
    go.disabled = true;
    const r = await api('POST', '/api/memory/near_items', uidBody({ text, status: f.status.value, event_date: f.date.value || null }));
    go.disabled = false;
    if (!r.ok) { fail(r, '添加'); return; }
    if (r.data.duplicate) toast('已经有一条一样的了', 'info'); else toast('已添加 · 从下一句回复起生效', 'ok');
    st.data.near_items = applyItem(st.data.near_items, r.data);
    render(); bumpUser();
  }
  async function editNear(n, f, save) {
    const text = f.inp.value.trim();
    if (!text) { f.inp.focus(); return; }
    const body = uidBody({});
    if (text !== n.text) body.text = text;
    if (f.status.value !== n.status) body.status = f.status.value;
    const ed = f.date.value || null;
    if (ed !== (n.event_date || null)) body.event_date = ed;
    if (Object.keys(body).length === 1) { cancelEdit(); return; }
    save.disabled = true;
    const r = await api('PATCH', `/api/memory/near_items/${encodeURIComponent(n.id)}`, body);
    save.disabled = false;
    if (!r.ok) { fail(r, '保存'); return; }
    st.editing = null;
    st.data.near_items = applyItem(st.data.near_items.filter((x) => x.id !== n.id), r.data);
    toast(r.data.unchanged ? '没有变化' : '已保存 · 从下一句回复起生效', r.data.unchanged ? 'info' : 'ok');
    render(); bumpUser();
  }
  async function removeItem(kind, item, text) {
    const short = text.length > 40 ? text.slice(0, 40) + '…' : text;
    const what = kind === 'facts' ? '这条事实' : kind === 'near_items' ? '这条近期事项' : '这段会话摘要';
    if (!window.confirm(`要删除${what}吗？\n\n${short}`)) return;
    const r = await api('DELETE', `/api/memory/${kind}/${encodeURIComponent(item.id)}?user_id=${encodeURIComponent(st.viewing)}`);
    if (!r.ok) { fail(r, '删除'); return; }
    const key = kind === 'facts' ? 'facts' : kind === 'near_items' ? 'near_items' : 'episodes';
    st.data[key] = st.data[key].filter((x) => x.id !== item.id);
    if (st.editing && st.editing.id === item.id) st.editing = null;
    toast('已删除 · 从下一句回复起生效', 'ok');
    render(); bumpUser();
  }

  // ------------------------------------------------------------ dialog
  function canClose() { return !st.editing || window.confirm('正在编辑的内容还没保存，要放弃吗？'); }
  function close() { if (canClose()) { st.editing = null; dlg.close(); } }
  $('memoryClose').addEventListener('click', close);
  dlg.addEventListener('cancel', (e) => { if (!canClose()) e.preventDefault(); else st.editing = null; });
  dlg.addEventListener('click', (e) => { if (e.target === dlg) close(); });   // backdrop
  $('memoryChip').addEventListener('click', open);

  return { st, probe, open, view, get available() { return st.available; } };
}
