// Browser mock of window.alice (npm run dev:web). Everything is fake but behaves like the real thing: the connection
// test walks its steps, downloads progress, the self-test reports one row at a time. State lives in localStorage.
//
// URL switches (all optional):  ?reset=1  fresh config      ?setup=done  skip the wizard (server mode)
//   ?mode=local|api|server       ?vram=8  fake GPU memory (GB)      ?platform=linux  non-Windows tool table
//   ?ws=ws://127.0.0.1:18970/ws  pet connects to a real (fake) server      ?confirm=1  show sample confirm cards
// window.__aliceMock: { pushConfirm(), command(cmd), emit(name, payload), errors(n) } for tests.
import type {
  ConfigFeedback,
  ConfirmRequest,
  ConnectionStep,
  DownloadItemStatus,
  ErrorRecord,
  PetCommand,
  SelfTestItem,
  ServerTestReport,
  ToolCallLog,
  ToolInfo,
  AliceApi,
  ApiProfile,
} from '@shared/api';
import { applyConfigPatch, defaultConfig, type AppConfig } from '@shared/config';
import appPackage from '../../../../package.json';
import { expandSelection, type Catalog } from '@shared/catalog';
import { TOOL_SPECS, defaultPolicies, isToolSupported } from '@shared/tools-spec';
import catalogJson from '../../../../resources/model-catalog.json';

const KEY = 'alice-mock-config-v1';
const q = new URLSearchParams(location.search);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

type Listener = (p: unknown) => void;
const subs = new Map<string, Set<Listener>>();
function emit(name: string, payload: unknown) {
  for (const cb of subs.get(name) ?? []) cb(payload);
  try {
    // other mock windows (pet / confirm pages open in other tabs)
    new BroadcastChannel('alice-mock').postMessage({ name, payload });
  } catch {
    /* no BroadcastChannel */
  }
}
function sub<T>(name: string, cb: (p: T) => void) {
  let s = subs.get(name);
  if (!s) subs.set(name, (s = new Set()));
  s.add(cb as Listener);
  return () => s!.delete(cb as Listener);
}

function loadConfig(): AppConfig {
  const base = defaultConfig('desk-mock0000-0000-000000000000', defaultPolicies());
  if (q.get('reset') === '1') localStorage.removeItem(KEY);
  let cfg = base;
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) cfg = applyConfigPatch(base, JSON.parse(raw));
  } catch {
    /* fresh */
  }
  if (q.get('setup') === 'done') {
    cfg = applyConfigPatch(cfg, {
      setupComplete: true,
      mode: (q.get('mode') as AppConfig['mode']) ?? 'server',
      server: {
        url: 'https://alice.example.com',
        hasPassword: true,
        last: { checkedAt: new Date().toISOString(), protocol: 'alicization.v0', features: ['client_tools'], brains: 3, personas: 2, instanceId: 'srv-mock' },
      },
    });
  } else if (q.get('mode')) cfg = applyConfigPatch(cfg, { mode: q.get('mode') as AppConfig['mode'] });
  return cfg;
}

const BRAINS = [
  { id: 'qwen38', arch: 'cascade', label: 'Qwen3.8 级联', note: '默认，最快', available: true },
  { id: 'flash', arch: 'cascade', label: 'DeepSeek Flash', note: '云端', available: true },
  { id: 'moss8b', arch: 'audio', label: 'MOSS-Audio 8B', note: '音频直接进模型', available: false },
];
const PERSONAS = [
  { id: 'alice', label: 'ALICE', summary_zh: '桌面语音助手', is_default: true },
  { id: 'helper', label: '通用助手', summary_zh: '简洁、客观的助手人格' },
];

export function createMock(): AliceApi {
  let cfg = loadConfig();
  let apiProfiles: ApiProfile[] = [];
  let feedback: ConfigFeedback = { state: 'loaded', time: new Date().toISOString(), errors: [], warnings: [] };
  const platform = q.get('platform') ?? 'win32';
  const save = (next = cfg) => localStorage.setItem(KEY, JSON.stringify(next));
  const secrets = new Set<string>();
  const catalog = catalogJson as unknown as Catalog;
  let downloads: DownloadItemStatus[] = [];
  let dlTimer: ReturnType<typeof setInterval> | null = null;
  let confirms: ConfirmRequest[] = [];
  let lastSelf: { at: string; platform: string; items: SelfTestItem[] } | null = null;

  const tools = (): ToolInfo[] =>
    TOOL_SPECS.map((s) => {
      const policy = cfg.tools.policies[s.name] ?? s.defaultPolicy;
      const supported = isToolSupported(s, platform);
      return {
        name: s.name,
        policy,
        supported,
        availability: !supported ? 'unavailable' : policy === 'off' ? 'off' : policy === 'ask' ? 'needs_confirm' : 'available',
        reason: supported ? undefined : `只在 ${s.platforms.join(' / ')} 上可用`,
      };
    });

  const errors: ErrorRecord[] = [
    {
      ts: new Date(Date.now() - 60_000).toISOString(), level: 'error', source: 'ws', code: 'close_1006', message: 'WebSocket closed abnormally (code 1006)',
      stack: null, context: { url: 'wss://alice.example.com/ws', reconnectIn: 2 }, app_version: '0.1.0', os: 'win32 10.0.26100 x64', session_id: 'sess-1a2b',
    },
    {
      ts: new Date(Date.now() - 3600_000).toISOString(), level: 'warn', source: 'tool', code: 'desktop_media', message: 'media keys are blocked by PowerShell Constrained Language Mode on this PC',
      stack: 'Error: media keys are blocked\n    at desktop_media (tools/impls.ts:96:14)\n    at ToolExecutor.run (tools/executor.ts:143:31)', context: { call_id: 'ct_8f2c01' }, app_version: '0.1.0', os: 'win32 10.0.26100 x64', session_id: null,
    },
  ];
  const recent: ToolCallLog[] = [
    { ts: new Date(Date.now() - 120_000).toISOString(), call_id: 'ct_a1', tool: 'desktop_open_app', args: { name: 'メモ帳' }, policy: 'ask', decision: 'allow', status: 'ok', ms: 2310, error: null },
    { ts: new Date(Date.now() - 300_000).toISOString(), call_id: 'ct_a0', tool: 'desktop_media', args: { action: 'play_pause' }, policy: 'allow', decision: 'auto', status: 'ok', ms: 412, error: null },
    { ts: new Date(Date.now() - 900_000).toISOString(), call_id: 'ct_9f', tool: 'desktop_clipboard_read', args: {}, policy: 'ask', decision: 'deny', status: 'denied', ms: 4022, error: 'the user declined' },
  ];

  const pushConfirm = (summary = '打开「微信」', tool = 'desktop_open_app') => {
    const id = `mock-${Math.random().toString(36).slice(2, 8)}`;
    confirms = [...confirms, { id, tool, summary, createdAt: Date.now(), timeoutMs: 15000 }];
    emit('confirm.requests', confirms);
    setTimeout(() => {
      if (confirms.some((c) => c.id === id)) {
        confirms = confirms.filter((c) => c.id !== id);
        emit('confirm.requests', confirms);
      }
    }, 15000);
  };
  if (q.get('confirm') === '1') {
    setTimeout(() => {
      pushConfirm();
      if (q.get('confirm2') === '1') pushConfirm('读取剪贴板里的文字', 'desktop_clipboard_read');
    }, 50);
  }

  const tickDownloads = () => {
    let active = 0;
    downloads = downloads.map((d) => {
      if (d.state !== 'downloading') return d;
      active++;
      const speed = 38 * 2 ** 20;
      const received = Math.min(d.size, d.received + speed * 0.25 + d.size * 0.03);
      const done = received >= d.size;
      return { ...d, received, speed, etaS: done ? null : Math.round((d.size - received) / speed), state: done ? 'done' : 'downloading' };
    });
    // keep two running
    let running = downloads.filter((d) => d.state === 'downloading').length;
    downloads = downloads.map((d) => (d.state === 'queued' && running < 2 ? (running++, { ...d, state: 'downloading' as const }) : d));
    emit('models.progress', downloads);
    if (!active && !downloads.some((d) => d.state === 'queued') && dlTimer) {
      clearInterval(dlTimer);
      dlTimer = null;
    }
  };

  const mock: AliceApi = {
    live: { check: async () => ({ gpu: null, remainingBytes: 0, diskOK: true }), status: async () => ({ stage: 'idle' }), start: async () => { throw Error('Desktop required'); }, stop: async () => {} },
    updates: {
      status: async () => ({ current: appPackage.version, auto: false, phase: 'idle' }),
      check: async () => {}, now: async () => {}, later: async () => {}, automatic: async () => {},
      onChange: () => () => {},
    },
    isMock: true,
    platform,
    app: {
      info: async () => ({
        name: 'ALICE', version: appPackage.version, platform, arch: 'x64', electron: '45.3.2', chrome: '156.0.8078.100', node: '24.22.2',
        locale: 'zh-CN', userData: 'C:\\Users\\you\\AppData\\Roaming\\ALICE', logsDir: 'C:\\Users\\you\\AppData\\Roaming\\ALICE\\logs',
        isPackaged: false, safeStorage: 'os',
      }),
      quit: async () => undefined,
      openExternal: async (u) => {
        window.open(u, '_blank', 'noopener');
        return true;
      },
    },
    config: {
      get: async () => structuredClone(cfg),
      update: async (patch) => {
        const next = applyConfigPatch(cfg, patch);
        save(next);
        cfg = next;
        emit('config.changed', structuredClone(cfg));
        feedback = { state: 'applied', time: new Date().toISOString(), errors: [], warnings: [] };
        emit('config.status', feedback);
        return structuredClone(cfg);
      },
      onChange: (cb) => sub('config.changed', cb),
      status: async () => feedback,
      onStatus: (cb) => sub('config.status', cb),
      showFile: async () => undefined,
    },
    secrets: {
      set: async (k, v) => {
        if (v) secrets.add(k);
        else secrets.delete(k);
      },
      has: async (k) => secrets.has(k),
    },
    server: {
      test: async (url, password) => {
        const steps: ConnectionStep[] = (['health', 'login', 'info', 'ws'] as const).map((id) => ({ id, state: 'pending' }));
        const report: ServerTestReport = {
          ok: false, steps, url: url.startsWith('http') ? url : `https://${url}`, instanceId: 'srv-mock', protocol: 'alicization.v0',
          features: ['client_tools'], clientTools: true, olderServer: false, brains: BRAINS, brainDefault: 'qwen38', personas: PERSONAS, personaDefault: 'alice',
        };
        const fail = /down/.test(url) ? 0 : password === 'wrong' || /fail/.test(url) ? 1 : -1;
        const results: ConnectionStep['result'][] = [
          { kind: 'health', sessions: 0 },
          { kind: 'login', required: !!password },
          { kind: 'info', protocol: report.protocol, brains: report.brains.length, personas: report.personas.length, older: false },
          { kind: 'ws', clientTools: report.clientTools },
        ];
        for (let i = 0; i < 4; i++) {
          steps[i] = { ...steps[i], state: 'running' };
          emit('server.testStep', steps[i]);
          await sleep(350 + i * 120);
          if (i === fail) {
            steps[i] = { ...steps[i], state: 'fail', detail: i === 0 ? '连不上服务器' : '密码不对', code: i === 0 ? 'network' : 'bad_password', ms: 180 };
            emit('server.testStep', steps[i]);
            for (let j = i + 1; j < 4; j++) {
              steps[j] = { ...steps[j], state: 'skip' };
              emit('server.testStep', steps[j]);
            }
            return report;
          }
          steps[i] = { ...steps[i], state: 'ok', ms: 40 + i * 37, result: results[i] };
          emit('server.testStep', steps[i]);
        }
        report.ok = true;
        cfg = applyConfigPatch(cfg, { server: { url: report.url, hasPassword: !!password, last: { checkedAt: new Date().toISOString(), protocol: report.protocol, features: report.features, brains: 3, personas: 2, instanceId: 'srv-mock' } } });
        save();
        emit('config.changed', structuredClone(cfg));
        return report;
      },
      onTestStep: (cb) => sub('server.testStep', cb),
      brains: async () => ({ items: BRAINS, default: 'qwen38', current: 'qwen38' }),
      personas: async () => ({ items: PERSONAS, default: 'alice' }),
      relogin: async () => true,
    },
    engine: {
      start: async () => {
        const ws = q.get('ws');
        if (cfg.mode !== 'server') return { ok: false, mode: cfg.mode, code: 'not_implemented', message: '完整语音对话需要连接服务器；配置和模型已保存。' };
        if (ws) return { ok: true, mode: 'server', wsUrl: ws, origin: ws.replace(/^ws/, 'http').replace(/\/ws$/, '') };
        return { ok: false, mode: 'server', code: 'unreachable', message: '浏览器模拟模式：没有真的服务器（加 ?ws=ws://… 连接测试服务器）' };
      },
      stop: async () => undefined,
    },
    hardware: {
      detect: async () => {
        await sleep(500);
        const vram = Number(q.get('vram') ?? 24) * 1024;
        const tier = vram >= 32 * 1024 ? 'large' : vram >= 24 * 1024 ? 'medium' : vram >= 20 * 1024 ? 'small' : 'none';
        return {
          platform, gpus: vram ? [{ name: 'NVIDIA GeForce RTX 4090', vramMB: vram, source: 'nvidia-smi' as const }] : [],
          totalRamMB: 65283, freeRamMB: 40112, disk: { path: 'D:\\ALICE\\models', freeMB: 512_000, totalMB: null }, recommendedTier: tier, note: '',
        };
      },
    },
    models: {
      catalog: async () => catalog,
      testBrain: async () => ({ ok: false, message: '浏览器预览无法启动本机模型，请在桌面应用中试运行。' }),
      plan: async (ids) => {
        const entries = expandSelection(catalog, ids, cfg.mode);
        const total = entries.reduce((n, e) => n + e.files.reduce((m, f) => m + f.size, 0), 0);
        const lic = new Map<string, { id: string; name: string; url: string; requiresAcceptance: boolean; models: string[] }>();
        for (const e of entries) {
          const L = catalog.licenses[e.license];
          const cur = lic.get(L.id) ?? { id: L.id, name: L.name, url: L.url, requiresAcceptance: L.requiresAcceptance, models: [] };
          cur.models.push(e.label);
          lic.set(L.id, cur);
        }
        return {
          modelIds: entries.map((e) => e.id), files: entries.flatMap((e) => e.files.map((f) => ({ modelId: e.id, path: f.path, size: f.size }))),
          totalBytes: total, alreadyBytes: 0, freeBytes: 512_000 * 2 ** 20, enoughSpace: true, licenses: [...lic.values()], dir: 'D:\\ALICE\\models',
        };
      },
      start: async (ids) => {
        const entries = expandSelection(catalog, ids, cfg.mode);
        downloads = entries.flatMap((e) =>
          e.files.map((f) => ({
            id: `${e.id}/${f.path}`, modelId: e.id, path: f.path, label: `${e.label} · ${f.path}`, size: f.size, received: 0, speed: 0, etaS: null,
            state: 'queued' as const, attempts: 0,
          })),
        );
        if (q.get('dlfail') === '1' && downloads[1]) downloads[1] = { ...downloads[1], state: 'error', error: 'checksum_mismatch', attempts: 2 };
        emit('models.progress', downloads);
        if (!dlTimer) dlTimer = setInterval(tickDownloads, 250);
        return { ok: true };
      },
      pause: async (id) => {
        downloads = downloads.map((d) => ((!id || d.id === id) && (d.state === 'downloading' || d.state === 'queued') ? { ...d, state: 'paused', speed: 0, etaS: null } : d));
        emit('models.progress', downloads);
      },
      resume: async (id) => {
        downloads = downloads.map((d) => ((!id || d.id === id) && (d.state === 'paused' || d.state === 'error') ? { ...d, state: 'queued', error: undefined } : d));
        if (!dlTimer) dlTimer = setInterval(tickDownloads, 250);
        emit('models.progress', downloads);
      },
      cancel: async (id) => {
        downloads = downloads.map((d) => ((!id || d.id === id) && d.state !== 'done' ? { ...d, state: 'cancelled', received: 0, speed: 0 } : d));
        emit('models.progress', downloads);
      },
      status: async () => downloads,
      onProgress: (cb) => sub('models.progress', cb),
      installed: async () => [
        { id: 'vad-silero', revision: 'b3e3ee3cce4c11ceb63b1a0b229d916069c1ddf6', bytes: 2328599, completedAt: new Date().toISOString() },
        { id: 'turn-smart-turn-v3', revision: 'f766f81d3cfdf7737ac64aad813d91bbfd56bf93', bytes: 8679182, completedAt: new Date().toISOString() },
      ],
      remove: async () => true,
      chooseDir: async () => 'D:\\ALICE\\models',
      defaultDir: async () => 'C:\\Users\\you\\AppData\\Roaming\\ALICE\\models',
    },
    api: {
      profiles: async component => structuredClone(apiProfiles.filter(p => p.component === component)),
      activateProfile: async id => {
        const profile = apiProfiles.find(p => p.id === id);
        if (!profile) throw Error('配置已删除');
        cfg = applyConfigPatch(cfg, { api: { [profile.component]: profile.endpoint } });
        save();
        emit('config.changed', structuredClone(cfg));
      },
      removeProfile: async id => { apiProfiles = apiProfiles.filter(p => p.id !== id); },
      ready: async () => cfg.api.llm.hasKey,
      chat: async () => { throw Error('请在桌面端试聊'); },
      cancel: async () => {},
      gpu: async () => null,
      voice: async () => { throw Error('请在 Windows 桌面端使用 GPU 语音'); },
      listen: async () => { throw Error('需要 Windows GPU 语音服务'); },
      uplink: () => {},
      onLive: () => () => {},
      onVoice: () => () => {},
      recognize: async () => { throw Error('请在 Windows 桌面端听写'); },
      synthesize: async () => { throw Error('请在 Windows 桌面端朗读'); },
      onDelta: () => () => {},
      test: async (component, c, key) => {
        await sleep(600);
        if (!key && !cfg.api[component].hasKey) return { ok: false, status: null, ms: 0, message: '还没有填 API Key' };
        if (key === 'bad') return { ok: false, status: 401, ms: 210, message: 'HTTP 401 Invalid API key' };
        cfg = applyConfigPatch(cfg, { api: { [component]: { ...c, hasKey: true } } });
        const id = JSON.stringify([component, c.provider, c.baseUrl, c.model]);
        apiProfiles = [...apiProfiles.filter(p => p.id !== id), { id, component, endpoint: { ...c, hasKey: true } }];
        save();
        emit('config.changed', structuredClone(cfg));
        return { ok: true, status: 200, ms: 180 + Math.round(Math.random() * 300), message: 'ok' };
      },
    },
    tools: {
      list: async () => tools(),
      setPolicy: async (name, policy) => {
        cfg = applyConfigPatch(cfg, { tools: { policies: { [name]: policy } } });
        save();
        emit('config.changed', structuredClone(cfg));
        return tools();
      },
      selfTest: async () => {
        const ids = ['powershell', 'server_feature', ...TOOL_SPECS.map((t) => t.name)];
        const items: SelfTestItem[] = [];
        for (const id of ids) {
          emit('tools.selfTestItem', { id, status: 'running', detail: '', ms: 0 });
          await sleep(160);
          const spec = TOOL_SPECS.find((t) => t.name === id);
          let it: SelfTestItem;
          if (spec && !isToolSupported(spec, platform)) it = { id, status: 'unavailable', detail: `这台电脑（${platform}）不支持；只在 Windows 上可用`, ms: 1 };
          else if (id === 'powershell') it = { id, status: platform === 'win32' ? 'ok' : 'unavailable', detail: platform === 'win32' ? 'PowerShell 5.1.26100（Desktop），FullLanguage' : '只在 Windows 上需要', ms: 412 };
          else if (id === 'server_feature') it = { id, status: 'ok', detail: '服务器会把电脑操作交给这台电脑执行', ms: 0 };
          else if (id === 'desktop_open_app') it = { id, status: 'ok', detail: '开始菜单 87 个快捷方式，应用列表 132 个，另有内置别名（记事本、计算器、设置等）', ms: 233 };
          else if (id === 'desktop_media' && q.get('clm') === '1') it = { id, status: 'fail', detail: 'PowerShell 处于 ConstrainedLanguage，Add-Type 被禁用，媒体键发不出去', ms: 380 };
          else it = { id, status: 'ok', detail: '可用', ms: 12 };
          items.push(it);
          emit('tools.selfTestItem', it);
        }
        lastSelf = { at: new Date().toISOString(), platform, items };
        return lastSelf;
      },
      lastSelfTest: async () => lastSelf,
      onSelfTestItem: (cb) => sub('tools.selfTestItem', cb),
      tryTool: async (id) => {
        await sleep(300);
        return { id, status: 'ok', detail: '已执行一次测试动作', ms: 300 };
      },
      recent: async () => recent,
      invoke: async (call) => {
        const spec = TOOL_SPECS.find((t) => t.name === call.name);
        const policy = cfg.tools.policies[call.name] ?? spec?.defaultPolicy ?? 'ask';
        if (policy === 'off') return { status: 'denied', data: {}, error: 'the user declined (this tool is turned off on this computer)' };
        return { status: 'ok', data: { mock: true }, error: null };
      },
      cancel: async (callId) => {
        const had = confirms.some((c) => c.id === callId);
        confirms = confirms.filter((c) => c.id !== callId);
        emit('confirm.requests', confirms);
        return { wasWaiting: had };
      },
      cancelAll: async () => {
        confirms = [];
        emit('confirm.requests', confirms);
      },
    },
    agents: {
      chooseWorkspace: async () => 'C:\\ALICE-test',
      hello: async () => ({ device_id: cfg.userId, boot_id: 'mock-boot-1', backends: [], active_sessions: [], last_event_seq: 0 }),
      command: async (cmd) => ({ command_id: cmd.command_id, backend: cmd.backend, status: 'rejected', error: 'mock mode' }),
      replaySince: async () => [],
      stopAll: async () => undefined,
      onEvent: (cb) => sub('agents.event', cb),
    },
    confirm: {
      onRequests: (cb) => sub('confirm.requests', cb),
      respond: async (id) => {
        confirms = confirms.filter((c) => c.id !== id);
        emit('confirm.requests', confirms);
      },
      ready: async () => confirms,
      setHeight: () => undefined,
    },
    pet: {
      show: async () => undefined,
      hide: async () => undefined,
      setStatus: async () => undefined,
      setClickThrough: async (on) => {
        cfg = applyConfigPatch(cfg, { pet: { clickThrough: on } });
        save();
      },
      setHoverCapture: async () => undefined,
      dragStart: async () => undefined,
      dragEnd: async () => undefined,
      resetPosition: async () => undefined,
      onCommand: (cb) => sub('pet.command', cb),
      setServerLists: async () => undefined,
      openSettings: async (page) => {
        window.open(`./settings.html?setup=done${page ? `&page=${page}` : ''}`, '_blank');
      },
      onReminder: (cb) => sub('reminder.fired', cb),
      onStatus: (cb) => sub('pet.status', cb),
    },
    windows: {
      minimize: async () => undefined,
      toggleMaximize: async () => undefined,
      close: async () => undefined,
      onNavigate: (cb) => sub('windows.navigate', cb),
    },
    logs: {
      write: (level, message) => console.debug(`[mock ${level}]`, message),
      report: (e) => {
        errors.unshift({ ts: new Date().toISOString(), level: e.level ?? 'error', source: e.source, code: e.code ?? null, message: e.message, stack: e.stack ?? null, context: e.context ?? null, app_version: '0.1.0', os: 'browser', session_id: null });
      },
      session: () => undefined,
      devlog: () => undefined,
      devlogFlush: async () => undefined,
      devlogStatus: async () => ({ enabled: true, supported: true, queued: 0, uploaded: 128, dropped: 0, lastError: null, lastUploadAt: Date.now() - 2000, clientSession: 'run-mock' }),
      recentErrors: async () => errors.slice(0, Number(q.get('errors') ?? 200)),
      clearErrors: async () => {
        errors.length = 0;
      },
      exportDiagnostics: async () => {
        await sleep(400);
        return { ok: true, path: 'C:\\Users\\you\\Downloads\\ALICE-diagnostics-20261113-210512.zip', bytes: 48213, files: ['logs/main.log', 'config.json'] };
      },
      openFolder: async () => undefined,
    },
    shortcuts: {
      set: async (name, acc) => {
        if (/F12$/i.test(acc)) return { ok: false, accelerator: acc, error: 'conflict' };
        cfg = applyConfigPatch(cfg, { shortcuts: { [name]: acc } });
        save();
        return { ok: true, accelerator: acc };
      },
      status: async () => ({
        togglePet: { ok: true, accelerator: cfg.shortcuts.togglePet },
        toggleMute: { ok: true, accelerator: cfg.shortcuts.toggleMute },
        interrupt: { ok: true, accelerator: cfg.shortcuts.interrupt },
      }),
    },
    setup: {
      finish: async () => {
        cfg = applyConfigPatch(cfg, { setupComplete: true });
        save();
        emit('config.changed', structuredClone(cfg));
        return { engine: null };
      },
      reopenWizard: async () => {
        cfg = applyConfigPatch(cfg, { setupComplete: false, setupStep: 0 });
        save();
        emit('config.changed', structuredClone(cfg));
        emit('windows.navigate', 'wizard');
      },
    },
  };

  try {
    new BroadcastChannel('alice-mock').onmessage = (m: MessageEvent<{ name: string; payload: unknown }>) => {
      for (const cb of subs.get(m.data.name) ?? []) cb(m.data.payload);
    };
  } catch {
    /* ignore */
  }
  (window as unknown as { __aliceMock: unknown }).__aliceMock = {
    pushConfirm,
    command: (cmd: PetCommand) => emit('pet.command', cmd),
    emit,
    config: () => cfg,
  };
  return mock;
}
