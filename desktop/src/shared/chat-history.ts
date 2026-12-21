import type { ChatMessage } from './api';

export type DisplayMessage = ChatMessage & { interrupted?: boolean };

/** Only send complete pairs. Keep the full transcript and interruption markers in the UI. */
export function completedHistory(messages: DisplayMessage[]): ChatMessage[] {
  const result: ChatMessage[] = [];
  for (let i = messages.length - 1; i > 0 && result.length < 20; i--) {
    if (messages[i].role === 'assistant' && !messages[i].interrupted && messages[i - 1].role === 'user') {
      result.push(messages[i], messages[--i]);
    }
  }
  return result.reverse();
}

export function assertChatMessages(messages: ChatMessage[], historyOnly = false): void {
  if (!Array.isArray(messages) || (!historyOnly && !messages.length) || messages.length > (historyOnly ? 20 : 21) ||
    messages.length % 2 !== (historyOnly ? 0 : 1) || messages.some((m, i) => m?.role !== (i % 2 ? 'assistant' : 'user') ||
      typeof m.content !== 'string' || !m.content.trim() || m.content.length > (i % 2 ? 8192 : 2000))) {
    throw Error('消息内容或长度有误。');
  }
}
