// A valid config change schedules one plan, coalescing updates while a manual batch or space check is active.
import type { AppConfig } from '@shared/config';
import type { Downloader } from './downloader';
import type { ModelManager } from './models';

export class AutoModelDownloads {
  private key = '';
  private generation = 0;
  private pending: string[] | null = null;
  private preparing = false;

  constructor(
    private readonly models: ModelManager,
    private readonly downloader: Downloader,
    private readonly report: (code: string, message: string) => void,
  ) {
    downloader.on('idle', () => this.schedule());
  }

  update(cfg: AppConfig): void {
    const m = cfg.models;
    const ids = Object.values(m.selected).filter(Boolean);
    const enabled = cfg.mode === 'local' && m.autoDownload && ids.length > 0;
    const key = enabled ? JSON.stringify([
      m.selected.asr, m.selected.llm, m.selected.tts, m.dir, m.source,
      m.source === 'custom' ? m.customBase : '', m.hasHfToken, [...m.acceptedLicenses].sort(),
    ]) : '';
    if (key === this.key) return;
    this.key = key;
    this.generation++;
    this.pending = enabled ? ids : null;
    this.downloader.retireAutomatic();
    if (enabled) {
      for (const [component, id] of Object.entries(m.selected)) {
        if (!id) continue;
        if (!this.models.catalog.models.some(item => item.id === id && item.component === component && item.modes.includes('local') && !item.hidden)) {
          this.pending = null;
          this.report('model_component', `models.selected.${component} 需要对应模块的可选模型 ID，自动下载未启动。`);
          return;
        }
      }
    }
    this.schedule();
  }

  private schedule(): void {
    if (!this.pending || this.preparing || !this.downloader.idle) return;
    const ids = this.pending;
    this.pending = null;
    this.preparing = true;
    const generation = this.generation;
    const current = () => generation === this.generation;
    const failed = (message: string) => {
      if (!current()) return;
      if (message.startsWith('license_not_accepted:')) {
        this.report('license_not_accepted', `尚未接受模型许可证 ${message.split(': ')[1]}，自动下载未启动。`);
      } else if (message === 'no_space') {
        this.report('no_space', '模型目录所在磁盘空间不足。请在模型页检查所需空间，腾出空间后重新启用自动下载。');
      } else {
        this.report('auto_download_failed', `自动下载未启动：${message}`);
      }
    };
    void this.models.start(ids, current).then(result => {
      if (!result.ok) failed(result.error ?? 'unknown');
    }).catch((error: unknown) => failed(error instanceof Error ? error.message : String(error))).finally(() => {
      this.preparing = false;
      this.schedule();
    });
  }
}
