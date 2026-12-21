import type { ClientAgentEventPayload } from './client-agents';
import type { uiMessages } from './i18n/ui';

export const moods = { joy: '开心', surprise: '惊喜', sadness: '难过', anger: '生气' };
export type Mood = keyof typeof moods;
export function moodFrom(value: unknown): Mood | null {
  return typeof value === 'string' && Object.hasOwn(moods, value) ? value as Mood : null;
}

export interface Cue {
  kind: 'reply' | 'info' | 'error' | 'reminder' | 'task' | 'suggestion';
  text: string;
  sub?: string;
  label?: string;
  responseId?: string;
  suggestionId?: string;
}

// Highlight an exact substring. Do not paraphrase deadlines, amounts, or task outcomes.
export function highlight(text: string) {
  const bounded = text.slice(0, 4096);
  const match = /\*\*([^*\n]{1,48})\*\*/u.exec(bounded) ??
    /(?:(?:今天|明天|后天|今日|明日|周[一二三四五六日])\s*)?(?:(?:上午|下午|晚上|午前|午後)\s*)?(?<![0-9])(?:[01]?\d|2[0-3])[:：][0-5]\d(?!\d)|(?<![\d.,])\d{1,12}(?:\.\d{1,2})?\s*(?:分钟|小时|点半|点|時|天|秒|项|个|件|%|元|円|GB|MB)|(?:结论|重点|下一步|注意)[：:]\s*[^。！？，\n]{1,32}/u.exec(bounded);
  if (!match) return { before: text, key: '', after: '' };
  return { before: text.slice(0, match.index), key: match[1] ?? match[0], after: text.slice(match.index + match[0].length) };
}

export function agentCue(ev: ClientAgentEventPayload, tr: (text: keyof typeof uiMessages) => string = text => text): Cue | null {
  const name = ({ codex: 'Codex', claude: 'Claude Code', agy: 'AGY', deepseek: 'DeepSeek Harness', workbuddy: 'WorkBuddy Code', custom: 'Custom ACP', codex_desktop: 'Codex' } as Record<string,string>)[ev.backend] ?? 'Agent';
  switch (ev.event_type) {
    case 'turn_started': return { kind: 'task', label: name, text: tr('任务已开始，完成后我会提醒你。') };
    case 'turn_complete': {
      const summary = typeof ev.payload?.summary === 'string' ? ev.payload.summary.trim() : '';
      return { kind: 'task', label: name + ' · ' + tr('已完成'), text: summary.slice(0, 600) || tr('任务已完成。') };
    }
    case 'turn_error': return { kind: 'task', label: name, text: ev.payload?.stop_reason === 'cancelled' ? tr('任务已取消。') : tr('任务未完成，请检查代理登录和工作区。') };
    case 'permission_request': return { kind: 'task', label: name, text: tr('等待你的确认，请查看旁边的授权窗口。') };
    case 'permission_resolved': return { kind: 'task', label: name, text: ev.payload?.decision === 'allow' ? tr('已允许本次操作。') : tr('本次操作未获授权。') };
    default: return null;
  }
}
