import { tr } from '@/i18n';
import { Cloud, Cpu, RotateCcw, Server } from 'lucide-react';
import { supportsLocalLive, type AppConfig } from '@shared/config';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Card, SectionTitle } from '@/components/brand';
import { ConnectionTest } from '@/components/connection-test';
import { LivePanel } from '@/components/live-panel';
import { ApiConfig } from '@/components/api-config';
import { alice } from '@/bridge';
import { t } from '@/i18n';

export function ConnectionPage({ cfg }: { cfg: AppConfig }) {
  const Icon = cfg.mode === 'local' ? Cpu : cfg.mode === 'api' ? Cloud : Server;
  return (
    <div className="space-y-5" data-testid="page-connection">
      <SectionTitle
        sub={cfg.mode === 'api' && tr("支持 OpenAI 兼容接口、Claude 和 Gemini 原生接口。填写地址、模型和密钥，测试成功后自动保存；聊天中可随时切换已保存的 API。")}
        right={
          <Button variant="outline" size="sm" onClick={() => void alice().setup.reopenWizard()} data-testid="rerun-wizard">
            <RotateCcw />
            {t.settings.connection.rerunWizard}
          </Button>
        }
      >
        {t.settings.connection.title}
      </SectionTitle>
      {cfg.mode !== 'api' && <Card className="flex items-center gap-4">
        <span className="flex size-11 items-center justify-center rounded-xl bg-primary text-primary-foreground">
          <Icon className="size-5" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="text-xs text-muted-foreground">{t.settings.connection.mode}</div>
          <div className="text-base font-semibold">{cfg.server.live ? 'ALICE Live' : cfg.mode ? t.settings.connection.modeNames[cfg.mode] : '—'}</div>
        </div>
        {cfg.mode === 'server' && !cfg.server.live && cfg.server.last ? (
          <div className="text-right text-xs text-muted-foreground">
            <div>
              {t.settings.connection.lastCheck}：{new Date(cfg.server.last.checkedAt).toLocaleString(document.documentElement.lang)}
            </div>
            <div className="mt-1 flex justify-end gap-1.5">
              <Badge variant="secondary" className="font-normal">{cfg.server.last.protocol ?? '?'}</Badge>
              {cfg.server.last.features.includes('client_tools') ? <Badge variant="secondary" className="font-normal">{t.wizard.server.clientTools}</Badge> : null}
            </div>
          </div>
        ) : null}
      </Card>}
      {cfg.server.live ? <LivePanel /> : cfg.mode === 'server' ? (
        <Card>
          <ConnectionTest cfg={cfg} compact />
          <p className="mt-4 border-t pt-3 text-xs leading-relaxed text-muted-foreground">{tr("连接自建 ALICE 时，识别、合成、轮次与记忆等模块由部署端配置。桌面端使用此处的地址建立会话。")}</p>
        </Card>
      ) : cfg.mode === 'api' ? (
        <>
          <ApiConfig cfg={cfg} />
          {supportsLocalLive(alice().platform) && <LivePanel optional />}
        </>
      ) : (
        <p className="rounded-xl border border-warning/40 bg-warning/10 px-4 py-3 text-sm">{tr("当前可在「模型与硬件」下载模型并试运行大脑。完整的本机语音会话引擎尚未接入。")}</p>
      )}
    </div>
  );
}
