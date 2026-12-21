import { describe, expect, it } from 'vitest';
import { agentCue, highlight, moodFrom } from '@shared/assistant-cues';
import { translateUi } from '@shared/i18n/translate';
import { applyConfigPatch, canTrustAgentServer, defaultConfig } from '@shared/config';
import { detectClientAgents } from '@shared/client-agents';
import { ConfirmBroker } from '../../src/main/tools/executor';

describe('ALICE assistant', () => {
  it('highlights exact information, with explicit emphasis taking precedence', () => {
    expect(highlight('明天 10:30 请来开会。')).toEqual({ before: '', key: '明天 10:30', after: ' 请来开会。' });
    expect(highlight('12:00 **12 项通过**。').key).toBe('12 项通过');
    expect(highlight('你好！').key).toBe('');
    expect(highlight('预算 35.20 元。').key).toBe('35.20 元');
    expect(highlight('重试 12345 秒。').key).not.toBe('2345 秒');
    expect(highlight('无效 29:30').key).toBe('');
  });
  it('ignores unknown emotions and does not put diagnostics into cues', () => {
    expect(moodFrom('joy')).toBe('joy');
    expect(moodFrom('constructor')).toBeNull();
    expect(moodFrom(null)).toBeNull();
    const base = { seq: 1, backend: 'codex', payload: { error: 'private', command: 'private' } };
    expect(agentCue({ ...base, event_type: 'activity' })).toBeNull();
    expect(agentCue({ ...base, event_type: 'turn_error' })?.text).not.toContain('private');
    expect(agentCue({ ...base, event_type: 'turn_complete', payload: { summary: '完成 2 项。' } })?.text).toBe('完成 2 项。');
    const completed = agentCue({ ...base, event_type: 'turn_complete', payload: { summary: '任务已完成。' } }, text => translateUi(text, 'en'));
    expect(completed).toEqual({ kind: 'task', label: 'Codex · Completed', text: '任务已完成。' });
  });
  it('requires explicit server trust and disables agents on server changes', () => {
    const cfg = defaultConfig('alice-test');
    expect(cfg.agents.enabled || cfg.logging.logTranscript || cfg.logging.uploadToServer).toBe(false);
    expect(canTrustAgentServer('http://127.0.0.1:18880')).toBe(true);
    for (const url of ['http://example.com','https://a:b@example.com','https://example.com/api','https://example.com/?x=1']) {
      expect(canTrustAgentServer(url)).toBe(false);
    }
    const enabled = applyConfigPatch(cfg, { agents: { enabled: true, trustedServer: cfg.server.url, workspaces: ['/workspace'] } });
    expect(enabled.agents.enabled).toBe(true);
    expect(applyConfigPatch(enabled, {server: {url:'https://example.com'}}).agents.enabled).toBe(false);
    expect(detectClientAgents({ features: ['client_agents'], client_agents: { version: 2 } })).toBeNull();
  });
  it('keeps an agent permission card across voice-tool cancellation', async () => {
    const broker = new ConfirmBroker();
    const ordinary = broker.ask('tool-1','tool','tool',undefined);
    const agent = broker.ask('acp:1','agent_codex','agent',undefined);
    expect(broker.cancelTools()).toBe(1);
    expect(await ordinary).toBe('cancelled');
    expect(broker.respond('acp:1','allow')).toBe(true);
    expect(await agent).toBe('allow');
  });
});
