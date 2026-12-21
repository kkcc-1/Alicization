import { createInterface } from 'node:readline';
const rl = createInterface({ input: process.stdin });
let resumed = [];
function send(o) { process.stdout.write(JSON.stringify(o) + '\n'); }
rl.on('line', (line) => {
  const m = JSON.parse(line);
  const { id, method, params = {} } = m;
  if (method === 'initialize') {
    const billing = process.env.MOCK_BILLING || 'account';
    send({
      jsonrpc: '2.0', id,
      result: {
        protocolVersion: 1,
        agentInfo: { name: 'mock-acp' },
        agentCapabilities: { loadSession: true, sessionCapabilities: { resume: {} }, auth: { status: {} } },
      },
    });
    send({ jsonrpc: '2.0', method: '_auth/status_update', params: { kind: billing, plan: billing === 'account' ? 'max' : 'payg' } });
  } else if (method === 'auth/status') {
    const billing = process.env.MOCK_BILLING || 'account';
    send({ jsonrpc: '2.0', id, result: { kind: billing } });
  } else if (method === 'session/new') {
    const modeList = process.env.MOCK_NO_ASK_MODE === '1'
      ? [{ id: 'yolo', name: 'Yolo' }]
      : [{ id: 'default', name: 'Default' }, { id: 'read-only', name: 'ReadOnly' }, { id: 'bypassPermissions', name: 'Bypass' }];
    send({
      jsonrpc: '2.0', id,
      result: { sessionId: 'sess-mock-1', modes: { availableModes: modeList, currentModeId: modeList[0].id } },
    });
  } else if (method === 'session/resume') {
    resumed.push(params.sessionId);
    const resumeModes = process.env.MOCK_RESUME_UNSAFE === '1'
      ? [{ id: 'yolo', name: 'Yolo' }]
      : [{ id: 'default', name: 'Default' }];
    send({
      jsonrpc: '2.0', id,
      result: { sessionId: params.sessionId, modes: { availableModes: resumeModes, currentModeId: resumeModes[0].id } },
    });
  } else if (method === 'session/set_mode') {
    send({ jsonrpc: '2.0', id, result: {} });
  } else if (method === 'session/prompt') {
    const txt = (params.prompt && params.prompt[0] && params.prompt[0].text) || '';
    if (txt.includes('UNSAFE_MODE_SWITCH')) {
      send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: params.sessionId, update: { sessionUpdate: 'current_mode_update', currentModeId: 'yolo' } } });
      return;
    }
    if (txt.includes('CHECK_ENV')) {
      const leaked = process.env.OPENAI_API_KEY ? 'LEAKED' : 'CLEAN';
      send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: params.sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ENV=' + leaked + ' key=sk-proj-' } } } });
      send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: params.sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'ABCDEF1234567890SECRET done.' } } } });
      send({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } });
    } else if (txt.includes('NEED_PERM')) {
      const permId = 999;
      const onPerm = (replyLine) => {
        const rm = JSON.parse(replyLine);
        if (rm.id !== permId) return;
        rl.removeListener('line', onPerm);
        const chosen = rm.result && rm.result.outcome && (rm.result.outcome.optionId || rm.result.outcome.outcome);
        send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: params.sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: chosen === 'opt_once' ? '模拟任务已获单次授权，未修改文件。' : chosen === 'opt_reject' ? '已拒绝模拟操作，未修改文件。' : '未选择单次授权。' } } } });
        send({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } });
      };
      rl.on('line', onPerm);
      send({
        jsonrpc: '2.0', id: permId, method: 'session/request_permission',
        params: {
          sessionId: params.sessionId,
          toolCall: { title: 'Edit file.ts', kind: 'edit' },
          options: [
            { optionId: 'opt_once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'opt_always', name: 'Allow always', kind: 'allow_always' },
            { optionId: 'opt_reject', name: 'Reject once', kind: 'reject_once' },
          ],
        },
      });
    } else {
      send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: params.sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'RESUMED=' + resumed.join(',') + ' ECHO=' + txt } } } });
      send({ jsonrpc: '2.0', id, result: { stopReason: 'end_turn' } });
    }
  }
});
