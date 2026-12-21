// Planning estimates for one local conversation. Sizes in GiB (2^30 bytes).
import type { AppConfig, UiLanguage } from './config';
import { translateUi } from './i18n/translate';
import type { Catalog, CatalogEntry, ModelComponent } from './catalog';

export interface MemoryRow {
  id: string;
  label: string;
  lowGiB: number | null;
  highGiB: number | null;
  note: string;
}
export interface ModelMemory {
  rows: MemoryRow[];
  lowGiB: number;
  highGiB: number;
  complete: boolean;
  assumptions: string;
}

const GiB = 2 ** 30;
const labels: Record<ModelComponent, string> = {
  vad: '人声检测', turn: '轮次判断', asr: '语音识别', llm: '对话大脑', tts: '语音合成',
};
const round = (n: number) => Math.round(n * 10) / 10;

function row(id: ModelComponent, note: string, low: number | null, high: number | null): MemoryRow {
  return { id, label: labels[id], note, lowGiB: low, highGiB: high };
}

function endpoint(id: ModelComponent, address: string): MemoryRow {
  try {
    const url = new URL(address);
    if (!['http:', 'https:'].includes(url.protocol)) return row(id, '服务地址无效', null, null);
    const host = url.hostname.toLowerCase();
    if (host === 'localhost' || host.endsWith('.localhost') || host === '[::1]' || host.startsWith('127.') || host === '0.0.0.0') {
      return row(id, '本机服务，需查看该进程实际加载的模型', null, null);
    }
    return row(id, '按远端执行估算', 0, 0);
  } catch {
    return row(id, '尚未填写服务地址', null, null);
  }
}

function localBrain(model: CatalogEntry, language: UiLanguage | null): MemoryRow {
  const file = model.files.find((f) => f.path.endsWith('.gguf'));
  if (!file || !model.verified) return row('llm', '缺少权重大小或显存资料', null, null);
  // FP16 K and V, batch 1, 4096 tokens. Hybrid 27B has 16 full-attention layers, plus recurrent state.
  const is38 = model.repo === 'unsloth/Qwen3.8-27B-GGUF';
  const layers = is38 ? 16 : ({ 'Qwen/Qwen3-4B-GGUF': 36, 'Qwen/Qwen3-8B-GGUF': 36, 'Qwen/Qwen3-14B-GGUF': 40 }[model.repo]);
  if (!layers) return row('llm', '缺少模型结构数据', null, null);
  const weights = file.size / GiB;
  const kv = 2 * 2 * layers * 4096 * (is38 ? 4 * 256 : 8 * 128) / GiB;
  const state = is38 ? 48 * 48 * 128 * 128 * 4 / GiB : 0;
  // Includes calculation buffers, backend allocations and the small convolution state.
  return row('llm', translateUi('{0}，权重 {1} GiB，加上缓存与运行开销', language, translateUi(model.label, language), round(weights)),
    weights + kv + state + 0.75, weights + kv + state + 2.5);
}

function localModule(id: 'asr' | 'llm' | 'tts', cfg: AppConfig, catalog: Catalog): MemoryRow {
  const model = catalog.models.find((m) => m.id === cfg.models.selected[id] && m.component === id && !m.hidden);
  if (!model) return row(id, '尚未选择已知模型', null, null);
  if (id === 'llm') return localBrain(model, cfg.general.language);
  if (id === 'tts' && model.id === 'tts-alice-v1') {
    return row(id, '单个 FP32 语音合成进程，含 S2-Pro 底座、增量权重和编解码器。项目实测约 22–26.8 GiB', 22, 28);
  }
  if (id === 'asr' && model.verified && ['asr-qwen3-0.6b', 'asr-qwen3-1.7b'].includes(model.id)) {
    const weights = model.files.filter((f) => f.path.endsWith('.safetensors')).reduce((n, f) => n + f.size, 0) / GiB;
    const large = model.id === 'asr-qwen3-1.7b';
    return row(id, large
      ? translateUi('{0}，权重 {1} GiB，线上识别进程实测 11.5 GiB', cfg.general.language, translateUi(model.label, cfg.general.language), round(weights))
      : translateUi('{0}，权重 {1} GiB，另预留 0.5–1.5 GiB 处理短句', cfg.general.language, translateUi(model.label, cfg.general.language), round(weights)),
    weights + 0.5, large ? 12 : weights + 1.5);
  }
  return row(id, translateUi('{0} · 缺少运行资料', cfg.general.language, translateUi(model.label, cfg.general.language)), null, null);
}

export function estimateModelMemory(cfg: AppConfig, catalog: Catalog): ModelMemory {
  const rows: MemoryRow[] = [];
  for (const id of ['vad', 'turn', 'asr', 'llm', 'tts'] as const) {
    if (!cfg.mode) rows.push(row(id, '尚未选择连接方式', null, null));
    else if (cfg.mode === 'server') rows.push(endpoint(id, cfg.server.url));
    else if (id === 'vad' || id === 'turn') rows.push(row(id, 'ONNX 在 CPU 运行', 0, 0));
    else if (cfg.mode === 'api') rows.push(endpoint(id, cfg.api[id].baseUrl));
    else rows.push(localModule(id, cfg, catalog));
  }
  return {
    lowGiB: round(rows.reduce((n, r) => n + (r.lowGiB ?? 0), 0)),
    highGiB: round(rows.reduce((n, r) => n + (r.highGiB ?? 0), 0)),
    complete: rows.every((r) => r.lowGiB !== null && r.highGiB !== null),
    rows: rows.map((r) => ({ ...r, lowGiB: r.lowGiB === null ? null : round(r.lowGiB), highGiB: r.highGiB === null ? null : round(r.highGiB) })),
    assumptions: cfg.mode === 'local'
      ? '单会话、每种模型一个进程、全部权重放在 GPU。大脑按 4,096 token、FP16 KV 缓存，另预留 0.75–2.5 GiB 工作区。Apple 芯片使用统一内存，系统、应用和桌宠渲染另占内存。'
      : '这里统计本机模型内存。远端计算计 0，本机服务由运营者查看实际占用。系统、浏览器和桌宠渲染另计。',
  };
}
