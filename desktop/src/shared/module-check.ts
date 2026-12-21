// Validate selections against the same pinned catalog shipped with the application.
import catalog from '../../resources/model-catalog.json';
import type { AppConfig } from './config';
import type { FileCheck } from './config-check';
import { ttsFormat } from './providers';

const COMPONENTS = ['asr', 'llm', 'tts'] as const;

// A base URL has a path prefix at most: adapters append their own API route.
export function httpBase(value: string): URL | null {
  try {
    if (!/^https?:\/\/[^/\\]/i.test(value.trim()) || /[?#\\\r\n\t]/.test(value)) return null;
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password && !url.search && !url.hash ? url : null;
  } catch {
    return null;
  }
}

export function hasApiRoute(url: URL, fish: boolean): boolean {
  return /(?:\/(?:chat\/completions|messages|audio\/(?:transcriptions|speech)|v1\/tts)|:(?:stream)?generateContent)\/*$/i.test(url.pathname) ||
    (fish && /\/v1\/*$/.test(url.pathname));
}

export function localBrainSelected(cfg: AppConfig): boolean {
  return catalog.models.some(m => m.id === cfg.models.selected.llm && m.component === 'llm' && m.verified && !m.hidden && m.modes.includes('local'));
}

export function checkModules(cfg: AppConfig): FileCheck {
  const errors: FileCheck['errors'] = [];
  const warnings: FileCheck['warnings'] = [];
  if (cfg.mode === 'local' || cfg.mode === 'api') {
    if (cfg.models.source === 'custom' && !httpBase(cfg.models.customBase)) {
      errors.push({ path: 'models.customBase', code: 'mirror_base', message: '自定义模型源需要 HTTP(S) 基础地址，且支持 /仓库/resolve/版本/文件 下载路径。请将访问令牌放入专用密钥字段。' });
    }
  }
  if (cfg.mode === 'local') {
    for (const component of COMPONENTS) {
      const id = cfg.models.selected[component];
      if (!id) continue;
      const model = catalog.models.find(item => item.id === id);
      if (!model || model.component !== component || model.hidden || !model.modes.includes('local')) {
        errors.push({ path: `models.selected.${component}`, code: 'model_component', message: `请选择 model-catalog.json 中 component 为 ${component} 且可选的本地模型 ID。不同组件的权重和加载方式不通用。` });
      }
    }
  }
  if (cfg.mode === 'api') {
    for (const component of COMPONENTS) {
      const ep = cfg.api[component];
      const path = `api.${component}`;
      if (component !== 'llm' && !ep.hasKey && !ep.baseUrl && !ep.model) continue;
      const fish = component === 'tts' && ttsFormat(ep.provider) === 'fish';
      if (ep.baseUrl || cfg.setupComplete) {
        const url = httpBase(ep.baseUrl);
        if (!url) {
          errors.push({ path: `${path}.baseUrl`, code: 'api_base', message: '请输入 HTTP(S) 基础地址，去掉用户名、密码、查询参数和片段。此适配器使用 HTTP 请求，无法连接 Realtime WebSocket。' });
        } else if (hasApiRoute(url, fish)) {
          errors.push({ path: `${path}.baseUrl`, code: 'api_route', message: fish ? 'Fish 适配器会自动附加 /v1/tts。请填写基础地址，例如 https://api.fish.audio。' : '这里填基础地址（例如 https://api.openai.com/v1），客户端会按组件附加具体接口路径。' });
        }
      }
      if (cfg.setupComplete && !ep.model.trim() && !fish) {
        errors.push({ path: `${path}.model`, code: 'no_model', message: '该接口需要服务商可用的模型名或部署 ID。' });
      }
      if (component === 'tts' && !fish && ep.referenceId) {
        warnings.push({ path: 'api.tts.referenceId', code: 'voice_format', message: 'referenceId 仅用于 Fish；当前兼容语音接口读取 api.tts.voice。' });
      }
    }
  }
  return { errors, warnings };
}
