// language.switch_suggested (servers with controller.language_switch_hint): the user asked in words for replies in
// another language (「说中文」「Can you speak English?」). She answered with one line saying where the setting is; the page
// offers the switch as a button under that reply. Pure helpers (browser checks); main.js draws it.

export const REPLY_LANGUAGES = ['ja', 'zh', 'en'];

// the button, in the language asked for (the user may not read the others)
const SUGGEST = { zh: '切换为中文回复', en: 'Switch replies to English', ja: '返事を日本語に切り替える' };
const DONE = { zh: '已切换为中文回复', en: 'Replies switched to English', ja: '返事を日本語に切り替えました' };

export function suggestLabel(target) { return SUGGEST[target] || SUGGEST.zh; }
export function doneLabel(target) { return DONE[target] || DONE.zh; }

// language.switched (controller.language_switch_mode: auto): the server already answers in the new language; the page
// keeps the select in step and offers an undo under the reply. Labels in the new language.
const NAMES = {
  zh: { ja: '日语', zh: '中文', en: '英语' },
  en: { ja: 'Japanese', zh: 'Chinese', en: 'English' },
  ja: { ja: '日本語', zh: '中国語', en: '英語' },
};
const SWITCHED = { zh: (to) => `已切换为${NAMES.zh[to]}回复`, en: (to) => `Replies switched to ${NAMES.en[to]}`,
                   ja: (to) => `返事を${NAMES.ja[to]}に切り替えました` };
const UNDO = { zh: '撤销', en: 'Undo', ja: '元に戻す' };
const UNDONE = { zh: (from) => `已改回${NAMES.zh[from]}回复`, en: (from) => `Replies back in ${NAMES.en[from]}`,
                 ja: (from) => `返事を${NAMES.ja[from]}に戻しました` };

export function switchedLabel(to) { return (SWITCHED[to] || SWITCHED.zh)(to); }
export function undoLabel(to) { return UNDO[to] || UNDO.zh; }
export function undoneLabel(to, from) { return (UNDONE[to] || UNDONE.zh)(from); }

// the language.switched detail -> {from, to, responseId}, or null when it is not usable
export function parseSwitched(d) {
  if (!d || typeof d !== 'object' || !REPLY_LANGUAGES.includes(d.to) || !REPLY_LANGUAGES.includes(d.from) || d.to === d.from) return null;
  return { from: d.from, to: d.to, responseId: typeof d.responseId === 'string' ? d.responseId : null };
}

// the event's detail -> {target, responseId, turnId}, or null when it is not usable
export function parseSuggestion(d) {
  if (!d || typeof d !== 'object' || !REPLY_LANGUAGES.includes(d.target)) return null;
  return { target: d.target, responseId: typeof d.responseId === 'string' ? d.responseId : null,
           turnId: typeof d.turnId === 'string' ? d.turnId : null };
}
