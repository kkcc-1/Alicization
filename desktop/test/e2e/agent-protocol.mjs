// Run with Node 24 and ALICE_PYTHON pointing at the server's Python environment.
// No sockets, model loads, or account credentials are required.
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { buildClientAgentReceipt, buildClientAgentEvent, parseClientAgentCommand } from '../../src/shared/client-agents.ts';

const root = resolve(import.meta.dirname, '../../..');
const python = (code, input = '') => execFileSync(process.env.ALICE_PYTHON || 'python3', ['-c', code], {
  cwd: root, input, encoding: 'utf8', env: { ...process.env, PYTHONPATH: resolve(root, 'src'), CUDA_VISIBLE_DEVICES: '' },
});
const wire = JSON.parse(python([
  'from alicization.serving.app import PROTOCOL_EVENT_BUILDERS',
  'cmd = dict(command_id="task", op="prompt", backend="codex", agent_session_id="s123", text="hello")',
  'print(PROTOCOL_EVENT_BUILDERS["client_agent.command"]("alice", cmd).to_json())',
].join('\n')));
const parsed = parseClientAgentCommand(wire);
assert.ok(parsed.ok);
assert.equal(parsed.command.session_id, 's123');
const { backend, session_id, command_id } = parsed.command;
const frames = [
  buildClientAgentReceipt('alice', { backend, session_id, command_id, status: 'accepted' }),
  buildClientAgentEvent('alice', { seq: 1, backend, session_id, event_type: 'turn_complete' }),
  ...(process.argv[2] ? JSON.parse(readFileSync(process.argv[2], 'utf8')) : []),
];
const count = python([
  'import json, sys',
  'from alicization.serving.protocol import parse_client_event',
  'events = [parse_client_event(frame) for frame in json.load(sys.stdin)]',
  'assert events[0].session_id == events[1].session_id == "s123"',
  'print(len(events))',
].join('\n'), JSON.stringify(frames));
assert.equal(Number(count), frames.length);
console.log('PASS Python server → desktop prompt → Python receipt/event and', frames.length - 2, 'Electron frames');
