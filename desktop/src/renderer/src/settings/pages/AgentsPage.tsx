import { tr } from '@/i18n';
import { useEffect, useState } from 'react';
import { FolderPlus, RefreshCw, X, ShieldCheck } from 'lucide-react';
import type { AppConfig, DeepPartial } from '@shared/config';
import { canTrustAgentServer, LIVE_AGENT_ORIGIN, supportsLocalLive } from '@shared/config';
import type { ClientAgentBackendDecl } from '@shared/client-agents';
import { alice } from '@/bridge';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Card, Row, SectionTitle } from '@/components/brand';

const adapters = () => ({ codex: 'codex / codex-acp', claude: 'claude / claude-agent-acp', agy: 'agy', deepseek: 'dsh acp', workbuddy: 'codebuddy --acp / cbc --acp', custom: 'ACP' });
const names = { codex: 'Codex', claude: 'Claude Code', agy: 'AGY', deepseek: 'DeepSeek Harness', workbuddy: 'WorkBuddy Code', custom: 'Custom ACP' } as const;
export function AgentsPage({ cfg, update }: { cfg: AppConfig; update: (p: DeepPartial<AppConfig>) => Promise<AppConfig> }) {
  const { agents, server } = cfg;
  const [backends, setBackends] = useState<ClientAgentBackendDecl[]>([]);
  const [refresh, setRefresh] = useState(0);
  const [error, setError] = useState('');
  useEffect(() => {
    let alive = true;
    void alice().agents.hello().then((snap) => { if (alive) setBackends(snap.backends); })
      .catch(() => { if (alive) setError(tr("无法读取本机代理状态。")); });
    return () => { alive = false; };
  }, [agents, refresh]);
  const origin = server.live ? LIVE_AGENT_ORIGIN : server.url;
  const allowed = cfg.mode === 'server' && (server.live || canTrustAgentServer(server.url));
  const ready = allowed && agents.workspaces.length > 0;
  const active = ready && agents.enabled && agents.trustedServer === origin;
  const title = server.live ? tr('通过本机 Live 使用代理') : tr('允许当前服务器调用本机代理');
  const change = async (patch: DeepPartial<AppConfig['agents']>) => {
    setError('');
    try { await update({ agents: patch }); }
    catch { setError(tr("代理设置未保存，请检查配置文件。")); }
  };
  const add = async () => {
    const path = await alice().agents.chooseWorkspace();
    if (path && !agents.workspaces.includes(path)) await change({ workspaces: [...agents.workspaces, path] });
  };
  return <div className="space-y-5" data-testid="page-agents">
    <SectionTitle sub={tr("通过语音把任务交给这台电脑上的代理。")}>{tr("本机代理")}</SectionTitle>
    <Card className="space-y-3">
      <Row label={title} hint={server.live ? undefined : allowed ? server.url : tr("请连接可信的 HTTPS 服务或本机环回地址。")}>
        <Switch aria-label={title} data-testid="agent-enable" checked={active} disabled={!ready}
          onCheckedChange={(enabled) => void change({ enabled, trustedServer: enabled ? origin : '' })} />
      </Row>
      <p className="text-sm leading-relaxed text-muted-foreground">
        {server.live ? tr("本地模式需单独授权。工作区路径、任务进度和结果会交给 Live，并可能作为对话内容发送到模型服务。") : tr("先选择专用工作区。开启后，服务器将收到目录路径、任务进度和结果。工作区只限定启动目录，文件访问还取决于代理自身的权限。关闭开关会终止正在运行的代理。")}</p>
      {!server.live && <div className="flex items-center gap-2 text-xs"><ShieldCheck size={16} />
        {server.last?.features.includes('client_agents') ? tr("上次连接检测到桌面代理支持") : tr("尚未检测到桌面代理支持，请在连接设置里测试服务器。")}
      </div>}
    </Card>
    <Card className="space-y-3">
      <Row label={tr("授权工作区")} hint={tr("第一项为默认目录。更改列表或代理设置会重置进行中的任务。")}>
        <Button variant="outline" size="sm" disabled={agents.workspaces.length >= 32} onClick={() => void add()}><FolderPlus />{tr("添加目录")}</Button>
      </Row>
      {agents.workspaces.map((path) => <div key={path} className="flex items-center gap-3 rounded-xl bg-muted px-3 py-2 text-sm">
        <code className="min-w-0 flex-1 truncate" title={path}>{path}</code>
        <button aria-label={tr("移除目录")} onClick={() => void change({ workspaces: agents.workspaces.filter(w => w !== path),
          ...(agents.workspaces.length === 1 ? { enabled: false, trustedServer: '' } : {}) })}><X size={16}/></button>
      </div>)}
    </Card>
    <Card className="divide-y">
      <Row label={tr("代理连接")} help={tr("本机代理需先登录。优先使用官方客户端，重新检测只检查程序。")}>
        <Button variant="ghost" size="sm" onClick={() => setRefresh(n => n + 1)}><RefreshCw />{tr("重新检测")}</Button>
      </Row>
      {(Object.keys(names) as (keyof typeof names)[]).map((key) =>
        key === 'custom' && !agents.backends.custom.command ? null : <Row key={key} label={names[key]} hint={!agents.backends[key].enabled ? tr("已关闭") : !active ? tr("等待授权") :
          backends.find(b => b.name === key)?.available ? tr("已检测到适配器") :
          !backends.find(b => b.name === key)?.workspaces?.length ? tr("工作区不可用，请重新添加目录") :
          tr("未检测到 ") + adapters()[key] + tr("。请检查 PATH，npm 安装还需要 Node.js。")}>
          <Switch aria-label={names[key]} checked={agents.backends[key].enabled}
            onCheckedChange={(enabled) => void change({ backends: { [key]: { enabled } } })} />
        </Row>)}
      {supportsLocalLive(alice().platform) && server.live && (
        <Row label={tr("Codex 语音操作电脑")} hint={alice().platform === 'darwin'
          ? tr("确认后，Codex 可查看和操作工作区外的应用。请登录 Codex CLI，按系统提示授予录屏和辅助功能权限。操作时请暂停 Skydive。")
          : tr("每次确认后，Codex 可查看屏幕、点击及输入，范围不限于工作区。需要已登录的 Codex CLI 和电脑操作权限。")}>
          <Switch aria-label={tr("Codex 语音操作电脑")} data-testid="agent-computer-use"
            disabled={!active || !agents.backends.codex.enabled} checked={active && agents.backends.codex.enabled && agents.computerUse}
            onCheckedChange={(computerUse) => void change({ computerUse })} />
        </Row>
      )}
    </Card>
    {error && <p role="alert">{error}</p>}
  </div>;
}
