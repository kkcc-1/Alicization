// Client tools v1, written against protocol-client-tools.md (§1-§4, §4b cancel, §4c details).
import { describe, expect, it, vi } from 'vitest';
import {
  buildClientToolResult,
  buildClientToolsUpdate,
  ClientToolBroker,
  DEFAULT_PARAMS,
  declarationsFor,
  detectClientTools,
  featuresOf,
  parseClientToolCall,
  parseClientToolCancel,
  validateDeclarations,
  type ClientToolResultMsg,
  type ToolDeclaration,
  type ToolOutcome,
} from '@shared/client-tools';
import { TOOL_SPECS } from '@shared/tools-spec';

const CT = { version: 1, max_tools: 24, timeout_s: 20, max_result_bytes: 16384, name_prefix: 'desktop_' };

describe('§1 feature detection', () => {
  it('reads the capability block flat on session.created (§4c)', () => {
    const ev = { type: 'session.created', instance_id: 'i', features: ['client_tools'], client_tools: CT };
    expect(detectClientTools(ev)).toEqual(CT);
    expect(featuresOf(ev)).toEqual(['client_tools']);
  });
  it('also accepts it nested under extra', () => {
    expect(detectClientTools({ extra: { features: ['client_tools'], client_tools: { ...CT, max_tools: 5 } } })?.max_tools).toBe(5);
  });
  it('no feature -> null (old server); bad numbers -> defaults', () => {
    expect(detectClientTools({ type: 'session.created', client_tools: CT })).toBeNull();
    expect(detectClientTools(null)).toBeNull();
    expect(detectClientTools({ features: ['client_tools'], client_tools: { timeout_s: -3 } })).toEqual(DEFAULT_PARAMS);
  });
  it('GET /api/info body', () => {
    expect(featuresOf({ protocol: 'alicization.v0', features: ['client_tools', 'x'] })).toEqual(['client_tools', 'x']);
  });
});

describe('§2 declarations', () => {
  const decls = declarationsFor(TOOL_SPECS);
  it('our tools pass the server rules', () => {
    expect(validateDeclarations(decls, CT)).toEqual([]);
    expect(decls.every((d) => d.timeout_s! >= 1 && d.timeout_s! <= 60)).toBe(true);
  });
  it('session.update carries client_tools {version: 1, tools}; [] clears', () => {
    expect(buildClientToolsUpdate('inst', decls)).toEqual({ type: 'session.update', instance_id: 'inst', client_tools: { version: 1, tools: decls } });
    expect(buildClientToolsUpdate('inst', [])).toEqual({ type: 'session.update', instance_id: 'inst', client_tools: { version: 1, tools: [] } });
  });
  it('one counter-example per rule', () => {
    const ok: ToolDeclaration = { name: 'desktop_x', description: 'd', parameters: { type: 'object', properties: {} } };
    expect(validateDeclarations(Array.from({ length: 25 }, (_, i) => ({ ...ok, name: `desktop_t${i}` })), CT).join()).toMatch(/too many/);
    expect(validateDeclarations([{ ...ok, name: 'run_shell' }], CT).join()).toMatch(/bad name/);
    expect(validateDeclarations([{ ...ok, name: 'desktop_Bad' }], CT).join()).toMatch(/bad name/);
    expect(validateDeclarations([{ ...ok, name: `desktop_${'a'.repeat(49)}` }], CT).join()).toMatch(/bad name/);
    expect(validateDeclarations([ok, ok], CT).join()).toMatch(/duplicate/);
    expect(validateDeclarations([{ ...ok, description: 'x'.repeat(601) }], CT).join()).toMatch(/description/);
    expect(validateDeclarations([{ ...ok, parameters: { type: 'array' } }], CT).join()).toMatch(/object schema/);
    expect(validateDeclarations([{ ...ok, parameters: { type: 'object', properties: { a: { description: 'é'.repeat(2100) } } } }], CT).join()).toMatch(/too large/);
    expect(validateDeclarations([{ ...ok, timeout_s: 61 }], CT).join()).toMatch(/timeout_s/);
    expect(validateDeclarations([{ ...ok, timeout_s: 0 }], CT).join()).toMatch(/timeout_s/);
  });
});

describe('§3 / §4 call and result', () => {
  it('parses a call; missing arguments = {}; timeout_ms default from the server params', () => {
    const p = parseClientToolCall({ type: 'client_tool.call', call_id: 'ct_1', name: 'desktop_open_app', arguments: { name: 'メモ帳' }, turn_id: 't', response_id: 'r', timeout_ms: 20000 });
    expect(p).toMatchObject({ ok: true, call: { call_id: 'ct_1', arguments: { name: 'メモ帳' }, timeout_ms: 20000 } });
    expect(parseClientToolCall({ type: 'client_tool.call', call_id: 'c', name: 'n' })).toMatchObject({ ok: true, call: { arguments: {}, timeout_ms: 20000 } });
    expect(parseClientToolCall({ type: 'client_tool.call', name: 'n' })).toMatchObject({ ok: false, callId: null });
    expect(parseClientToolCall({ type: 'client_tool.call', call_id: 'c', name: 'n', arguments: [1] })).toMatchObject({ ok: false, callId: 'c' });
  });
  it('builds results with exactly the protocol fields and statuses', () => {
    expect(buildClientToolResult('i', 'c', 'ok', { opened: 'メモ帳' }, null)).toEqual({ type: 'client_tool.result', instance_id: 'i', call_id: 'c', status: 'ok', data: { opened: 'メモ帳' }, error: null });
    expect(buildClientToolResult('i', 'c', 'denied', null, 'the user declined').data).toEqual({});
    expect(buildClientToolResult('i', 'c', 'error', 'text', 'x').data).toEqual({ value: 'text' });
    for (const s of ['ok', 'error', 'denied', 'timeout', 'unavailable'] as const) expect(buildClientToolResult('i', 'c', s, {}, null).status).toBe(s);
    expect(() => buildClientToolResult('i', 'c', 'rejected' as never, {}, null)).toThrow();
  });
  it('parses cancels (§4b)', () => {
    expect(parseClientToolCancel({ type: 'client_tool.cancel', call_id: 'c', reason: 'timeout' })).toEqual({ ok: true, callId: 'c', reason: 'timeout' });
    expect(parseClientToolCancel({ type: 'client_tool.cancel' })).toMatchObject({ ok: false });
  });
});

function harness(execute: (c: { call_id: string }) => Promise<ToolOutcome>, opts: { cancelPending?: (id: string) => Promise<{ wasWaiting: boolean }> } = {}) {
  const sent: ClientToolResultMsg[] = [];
  const logs: [string, Record<string, unknown>][] = [];
  let inst: string | null = 'inst-1';
  const broker = new ClientToolBroker({
    execute,
    cancelPending: opts.cancelPending,
    send: (m) => {
      sent.push(m);
      return true;
    },
    instanceId: () => inst,
    log: (k, d) => logs.push([k, d]),
  });
  return { broker, sent, logs, setInstance: (v: string | null) => (inst = v) };
}

const ev = (id: string, extra: Record<string, unknown> = {}) => ({ type: 'client_tool.call', call_id: id, name: 'desktop_system_info', arguments: {}, timeout_ms: 20000, ...extra });
const ok: ToolOutcome = { status: 'ok', data: { a: 1 }, error: null };

describe('broker: one result per call', () => {
  it('normal round trip', async () => {
    const h = harness(async () => ok);
    await h.broker.handle(ev('c1'));
    expect(h.sent).toEqual([{ type: 'client_tool.result', instance_id: 'inst-1', call_id: 'c1', status: 'ok', data: { a: 1 }, error: null }]);
  });

  it('duplicate call_id is ignored', async () => {
    const exec = vi.fn(async () => ok);
    const h = harness(exec);
    await h.broker.handle(ev('c1'));
    await h.broker.handle(ev('c1'));
    expect(exec).toHaveBeenCalledTimes(1);
    expect(h.sent).toHaveLength(1);
    expect(h.logs.some(([k]) => k === 'duplicate')).toBe(true);
  });

  it('a call without arguments object still gets an error result for its call_id', async () => {
    const h = harness(async () => ok);
    await h.broker.handle({ type: 'client_tool.call', call_id: 'bad', name: 'x', arguments: 'nope' });
    expect(h.sent[0]).toMatchObject({ call_id: 'bad', status: 'error' });
  });

  it('executor exceptions become status error', async () => {
    const h = harness(async () => {
      throw new Error('kaput');
    });
    await h.broker.handle(ev('c2'));
    expect(h.sent[0]).toMatchObject({ status: 'error', error: 'kaput' });
  });

  it('a result that finishes after the server deadline is dropped and logged as late', async () => {
    vi.useFakeTimers();
    try {
      let finish!: (o: ToolOutcome) => void;
      const h = harness(() => new Promise((r) => (finish = r)));
      const p = h.broker.handle(ev('c3', { timeout_ms: 1000 }));
      await vi.advanceTimersByTimeAsync(1500);
      finish(ok);
      await p;
      expect(h.sent).toHaveLength(0);
      expect(h.logs.filter(([k]) => k === 'late').length).toBeGreaterThanOrEqual(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it('disconnect ends pending calls; their results are not sent (unknown call afterwards)', async () => {
    let finish!: (o: ToolOutcome) => void;
    const h = harness(() => new Promise((r) => (finish = r)));
    const p = h.broker.handle(ev('c4'));
    expect(h.broker.pendingIds).toEqual(['c4']);
    expect(h.broker.disconnect()).toEqual(['c4']);
    h.setInstance(null);
    finish(ok);
    await p;
    expect(h.sent).toHaveLength(0);
    expect(h.logs.some(([k]) => k === 'unknown_call')).toBe(true);
  });

  it('a session that changed under a running call does not get its result', async () => {
    let finish!: (o: ToolOutcome) => void;
    const h = harness(() => new Promise((r) => (finish = r)));
    const p = h.broker.handle(ev('c5'));
    h.setInstance('inst-2');
    finish(ok);
    await p;
    expect(h.sent).toHaveLength(0);
  });

  it('calls arriving with no session are dropped', async () => {
    const exec = vi.fn(async () => ok);
    const h = harness(exec);
    h.setInstance(null);
    await h.broker.handle(ev('c6'));
    expect(exec).not.toHaveBeenCalled();
  });
});

describe('broker: client_tool.cancel (§4b)', () => {
  it('cancel while asking: the tool never runs and nothing is sent', async () => {
    const ran = vi.fn();
    let release!: (o: ToolOutcome) => void;
    // the executor stands in for "waiting on the confirmation card"
    const h = harness(
      () =>
        new Promise<ToolOutcome>((r) => {
          release = (o) => {
            if (o.status === 'ok') ran();
            r(o);
          };
        }),
      {
        cancelPending: async () => {
          // the main process closes the card: the executor resolves as withdrawn, without running the tool
          release({ status: 'unavailable', data: {}, error: 'withdrawn', withdrawn: true });
          return { wasWaiting: true };
        },
      },
    );
    const p = h.broker.handle(ev('k1'));
    expect(await h.broker.handleCancel({ type: 'client_tool.cancel', call_id: 'k1', reason: 'reply_cancelled' })).toBe('closed_confirmation');
    await p;
    expect(ran).not.toHaveBeenCalled();
    expect(h.sent).toHaveLength(0);
    expect(h.logs.some(([k, d]) => k === 'cancel' && d.state === 'waiting_confirmation')).toBe(true);
    expect(h.logs.some(([k]) => k === 'cancelled')).toBe(true);
  });

  it('withdrawn outcome arriving before the cancel reply is still suppressed', async () => {
    let release!: (o: ToolOutcome) => void;
    let replyCancel!: (v: { wasWaiting: boolean }) => void;
    const h = harness(() => new Promise<ToolOutcome>((r) => (release = r)), { cancelPending: () => new Promise((r) => (replyCancel = r)) });
    const p = h.broker.handle(ev('k2'));
    const c = h.broker.handleCancel({ type: 'client_tool.cancel', call_id: 'k2', reason: 'timeout' });
    release({ status: 'unavailable', data: {}, error: 'withdrawn', withdrawn: true });
    await p;
    replyCancel({ wasWaiting: true });
    await c;
    expect(h.sent).toHaveLength(0);
  });

  it('cancel while running: the result is still sent when it finishes', async () => {
    let finish!: (o: ToolOutcome) => void;
    const h = harness(() => new Promise((r) => (finish = r)), { cancelPending: async () => ({ wasWaiting: false }) });
    const p = h.broker.handle(ev('k3'));
    expect(await h.broker.handleCancel({ type: 'client_tool.cancel', call_id: 'k3', reason: 'timeout' })).toBe('running');
    finish(ok);
    await p;
    expect(h.sent).toHaveLength(1);
    expect(h.sent[0].call_id).toBe('k3');
  });

  it('cancel after the result / for an unknown call is ignored (logged)', async () => {
    const cancelPending = vi.fn(async () => ({ wasWaiting: false }));
    const h = harness(async () => ok, { cancelPending });
    await h.broker.handle(ev('k4'));
    expect(await h.broker.handleCancel({ type: 'client_tool.cancel', call_id: 'k4', reason: 'closing' })).toBe('ignored');
    expect(await h.broker.handleCancel({ type: 'client_tool.cancel', call_id: 'nobody', reason: 'closing' })).toBe('ignored');
    expect(h.sent).toHaveLength(1);
    expect(h.logs.filter(([k]) => k === 'cancel').map(([, d]) => d.state)).toEqual(['answered', 'unknown']);
    expect(cancelPending).toHaveBeenCalledTimes(2);
  });
});
