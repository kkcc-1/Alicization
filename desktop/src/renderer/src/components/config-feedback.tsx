import { tr } from '@/i18n';
import { CheckCircle2, CircleAlert, FileJson2, FolderOpen } from 'lucide-react';
import { useState } from 'react';
import type { AppInfo, ConfigFeedback } from '@shared/api';
import { alice } from '@/bridge';
import { Card, Details, SectionTitle } from './brand';
import { Button } from './ui/button';

export function feedbackLabel(status: ConfigFeedback | null) {
  if (!status) return tr("正在读取配置");
  if (status.state === 'rejected' || status.errors.length) return tr("配置文件有错误");
  if (status.warnings.length) return tr("配置已载入，含提示");
  return status.state === 'loaded' ? tr("配置已载入") : tr("配置已应用");
}

export function ConfigPage({ info, status }: { info: AppInfo | null; status: ConfigFeedback | null }) {
  const [failure, setFailure] = useState('');
  const invalid = !!status && (status.state === 'rejected' || status.errors.length > 0);
  const path = info ? info.userData + (info.platform === 'win32' ? '\\' : '/') + 'config.json' : tr("读取中…");
  async function reveal() {
    setFailure('');
    try {
      await alice().config.showFile();
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
    }
  }
  return (
    <div className="space-y-5" data-testid="page-config">
      <SectionTitle sub={tr("用编辑器或 AI 助手修改 JSON。保存后，桌面端会自动校验并读取。")}>{tr("配置文件")}</SectionTitle>
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex min-w-0 flex-1 items-center gap-3">
            <FileJson2 className="size-8 shrink-0 text-muted-foreground" />
            <div className="min-w-0">
              <h3 className="font-semibold">config.json</h3>
              <p data-selectable className="break-all font-mono text-xs leading-relaxed text-muted-foreground">
                {path}
              </p>
            </div>
          </div>
          <Button variant="outline" size="sm" disabled={alice().isMock} onClick={() => void reveal()}>
            <FolderOpen />
            {tr("定位文件")}</Button>
        </div>
        {failure && (
          <p role="alert" className="mt-2 text-sm text-destructive">
            {failure}
          </p>
        )}
      </Card>
      <Card>
        <div className="flex items-center gap-2 text-sm font-semibold">
          {invalid ? <CircleAlert className="size-4 text-destructive" /> : <CheckCircle2 className="size-4 text-success" />}
          <span role="status">{feedbackLabel(status)}</span>
          {status && (
            <time className="ml-auto text-xs font-normal text-muted-foreground" dateTime={status.time}>
              {new Date(status.time).toLocaleString(document.documentElement.lang)}
            </time>
          )}
        </div>
        {invalid && (
          <p className="mt-3 text-sm">
            {tr("请修正以下字段并重新保存。")}{status?.state === 'rejected' && tr("当前窗口仍显示最近一次有效配置。")}
          </p>
        )}
        {status &&
          [...status.errors, ...status.warnings].map((issue, i) => (
            <div className="mt-3 border-t pt-3 text-sm" key={i}>
              <code className="block text-xs font-semibold" data-selectable>
                {issue.path || 'config.json'}
              </code>
              <span className="text-muted-foreground" data-selectable>
                {issue.message}
              </span>
            </div>
          ))}
      </Card>
      <Details title={tr("常用配置字段")} icon={<FileJson2 size={17} />}>
        <dl className="field-guide">
          {[
            ['server.url', tr("自建 ALICE 服务地址。语音识别、合成、轮次判断等服务参数由部署端加载。")],
            ['audio', tr("调整麦克风处理、起播和恢复缓冲。协议采样率、包大小与服务器保持一致。")],
            ['models.selected', tr("本机识别、大脑与语音合成模型的目录 ID。模型文件保存在 models.dir。")],
            ['models.autoDownload', tr("本机模式开启后，保存所选模型会按目录与许可设置自动下载依赖。")],
            ['api', tr("分别设置 llm、asr、tts 的服务商、模型与接口地址。")],
            ['secrets', tr("初次导入密码、API Key 或模型下载令牌。密钥导入后会从 JSON 中移除。")],
          ].map(([key, desc]) => (
            <div key={key}>
              <dt data-selectable>{key}</dt>
              <dd>{desc}</dd>
            </div>
          ))}
        </dl>
      </Details>
    </div>
  );
}
