// Sandboxed preload: exposes exactly one typed object, window.alice, built from ipcRenderer.invoke / send. No Node
// APIs reach the page.
import { contextBridge, ipcRenderer } from 'electron';
import type { AliceApi } from '@shared/api';

type Cb = (payload: never) => void;
const subs = new Map<string, Set<Cb>>();
ipcRenderer.on('alice:event', (_e, name: string, payload: unknown) => {
  const set = subs.get(name);
  if (set) for (const cb of set) (cb as (p: unknown) => void)(payload);
});
function sub<T>(name: string, cb: (p: T) => void): () => void {
  let set = subs.get(name);
  if (!set) subs.set(name, (set = new Set()));
  set.add(cb as Cb);
  return () => set!.delete(cb as Cb);
}
const inv =
  (name: string) =>
  (...args: unknown[]) =>
    ipcRenderer.invoke(`alice:${name}`, ...args);
const send =
  (name: string) =>
  (...args: unknown[]) =>
    ipcRenderer.send(`alice:${name}`, ...args);

const api: AliceApi = {
  updates: {
    status: inv('updates.status') as never, check: inv('updates.check') as never,
    now: inv('updates.now') as never, later: inv('updates.later') as never,
    automatic: inv('updates.auto') as never, onChange: cb => sub('updates.changed', cb),
  },
  live: { check: inv('live.check') as never, status: inv('live.status') as never, start: inv('live.start') as never, stop: inv('live.stop') as never },
  isMock: false,
  platform: process.platform,
  app: { info: inv('app.info') as AliceApi['app']['info'], quit: inv('app.quit') as never, openExternal: inv('app.openExternal') as never },
  config: {
    get: inv('config.get') as never,
    update: inv('config.update') as never,
    onChange: (cb) => sub('config.changed', cb),
    status: inv('config.status') as never,
    onStatus: (cb) => sub('config.status', cb),
    showFile: inv('config.showFile') as never,
  },
  secrets: { set: inv('secrets.set') as never, has: inv('secrets.has') as never },
  server: {
    test: inv('server.test') as never,
    onTestStep: (cb) => sub('server.testStep', cb),
    brains: inv('server.brains') as never,
    personas: inv('server.personas') as never,
    relogin: inv('server.relogin') as never,
  },
  engine: { start: inv('engine.start') as never, stop: inv('engine.stop') as never },
  hardware: { detect: inv('hardware.detect') as never },
  models: {
    testBrain: inv('models.testBrain') as never,
    catalog: inv('models.catalog') as never,
    plan: inv('models.plan') as never,
    start: inv('models.start') as never,
    pause: inv('models.pause') as never,
    resume: inv('models.resume') as never,
    cancel: inv('models.cancel') as never,
    status: inv('models.status') as never,
    onProgress: (cb) => sub('models.progress', cb),
    installed: inv('models.installed') as never,
    remove: inv('models.remove') as never,
    chooseDir: inv('models.chooseDir') as never,
    defaultDir: inv('models.defaultDir') as never,
  },
  api: {
    profiles: inv('api.profiles') as never,
    activateProfile: inv('api.activateProfile') as never,
    removeProfile: inv('api.removeProfile') as never,
    test: inv('api.test') as never,
    ready: inv('api.ready') as never,
    chat: inv('api.chat') as never,
    onDelta: (cb) => sub('api.delta', cb),
    cancel: inv('api.cancel') as never,
    gpu: inv('api.gpu') as never,
    voice: inv('api.voice') as never,
    listen: inv('api.listen') as never,
    uplink: send('api.uplink'),
    onLive: cb => sub('api.live', cb),
    onVoice: cb => sub('api.voicePart', cb),
    recognize: inv('api.recognize') as never,
    synthesize: inv('api.synthesize') as never,
  },
  tools: {
    list: inv('tools.list') as never,
    setPolicy: inv('tools.setPolicy') as never,
    selfTest: inv('tools.selfTest') as never,
    lastSelfTest: inv('tools.lastSelfTest') as never,
    onSelfTestItem: (cb) => sub('tools.selfTestItem', cb),
    tryTool: inv('tools.tryTool') as never,
    recent: inv('tools.recent') as never,
    invoke: inv('tools.invoke') as never,
    cancel: inv('tools.cancel') as never,
    cancelAll: inv('tools.cancelAll') as never,
  },
  agents: {
    chooseWorkspace: inv('agents.chooseWorkspace') as never,
    hello: inv('agents.hello') as never,
    command: inv('agents.command') as never,
    replaySince: inv('agents.replaySince') as never,
    stopAll: inv('agents.stopAll') as never,
    onEvent: (cb) => sub('agents.event', cb),
  },
  confirm: {
    onRequests: (cb) => sub('confirm.requests', cb),
    respond: inv('confirm.respond') as never,
    ready: inv('confirm.ready') as never,
    setHeight: send('confirm.height') as never,
  },
  pet: {
    show: inv('pet.show') as never,
    hide: inv('pet.hide') as never,
    setStatus: inv('pet.setStatus') as never,
    setClickThrough: inv('pet.setClickThrough') as never,
    setHoverCapture: inv('pet.setHoverCapture') as never,
    dragStart: inv('pet.dragStart') as never,
    dragEnd: inv('pet.dragEnd') as never,
    resetPosition: inv('pet.resetPosition') as never,
    onCommand: (cb) => sub('pet.command', cb),
    setServerLists: inv('pet.setServerLists') as never,
    openSettings: inv('pet.openSettings') as never,
    onReminder: (cb) => sub('reminder.fired', cb),
    onStatus: (cb) => sub('pet.status', cb),
  },
  windows: {
    minimize: inv('windows.minimize') as never,
    toggleMaximize: inv('windows.toggleMaximize') as never,
    close: inv('windows.close') as never,
    onNavigate: (cb) => sub('windows.navigate', cb),
  },
  logs: {
    write: send('logs.write') as never,
    report: send('logs.report') as never,
    session: send('logs.session') as never,
    devlog: send('logs.devlog') as never,
    devlogFlush: inv('logs.devlogFlush') as never,
    devlogStatus: inv('logs.devlogStatus') as never,
    recentErrors: inv('logs.recentErrors') as never,
    clearErrors: inv('logs.clearErrors') as never,
    exportDiagnostics: inv('logs.exportDiagnostics') as never,
    openFolder: inv('logs.openFolder') as never,
  },
  shortcuts: { set: inv('shortcuts.set') as never, status: inv('shortcuts.status') as never },
  setup: { finish: inv('setup.finish') as never, reopenWizard: inv('setup.reopenWizard') as never },
};

contextBridge.exposeInMainWorld('alice', api);
