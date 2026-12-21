#!/usr/bin/env node
// Build resources/model-catalog.json: pinned revisions, per-file size and sha256.
//
//   node scripts/build-catalog.mjs [--local-cache <HF hub dir>] [--out resources/model-catalog.json]
//
// For each entry the HF API (https://huggingface.co/api/models/<repo>/revision/<rev>?blobs=true) gives file sizes and
// the sha256 of LFS files; small non-LFS files are downloaded once to hash them. Repositories the API refuses
// anonymously (private / gated) are read from a local HF cache snapshot of the same revision when --local-cache is
// given (verified_by: local-cache); otherwise they are written with verified: false.
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const args = process.argv.slice(2);
const opt = (name, d) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : d;
};
const LOCAL = opt('--local-cache', '');
const OUT = resolve(root, opt('--out', 'resources/model-catalog.json'));
const MAX_HASH_DOWNLOAD = 32 * 1024 * 1024;

const LICENSES = {
  mit: { id: 'mit', name: 'MIT License', url: 'https://opensource.org/license/mit', requiresAcceptance: false, summary_zh: '宽松的开源许可，可商用，需保留版权声明。' },
  'bsd-2-clause': { id: 'bsd-2-clause', name: 'BSD 2-Clause License', url: 'https://opensource.org/license/bsd-2-clause', requiresAcceptance: false, summary_zh: '宽松的开源许可，可商用，需保留版权声明。' },
  'apache-2.0': { id: 'apache-2.0', name: 'Apache License 2.0', url: 'https://www.apache.org/licenses/LICENSE-2.0', requiresAcceptance: false, summary_zh: '宽松的开源许可，可商用，需保留版权和 NOTICE。' },
  'fish-audio-research': {
    id: 'fish-audio-research',
    name: 'Fish Audio Research License',
    url: 'https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md',
    requiresAcceptance: true,
    summary_zh: '非商用研究许可：只能用于研究和非商业用途，商用需要另找 Fish Audio 授权；不能用它的输出训练其他基础模型。下载即表示你同意这份许可。',
  },
};

// id, component, modes, label, description, repo, revision, include (exact paths), license, vram, requires, required, tier
const SPEC = [
  {
    id: 'vad-silero', component: 'vad', modes: ['local', 'api'], label: 'Silero VAD（语音活动检测）',
    description_zh: '判断麦克风里是不是有人在说话。约 2 MB，CPU 运行。',
    repo: 'istupakov/silero-vad-onnx', revision: 'b3e3ee3cce4c11ceb63b1a0b229d916069c1ddf6',
    include: ['silero_vad.onnx', 'LICENSE.txt'], license: 'mit', vram_gb: 0, requires: [], required: true, tier: 0,
  },
  {
    id: 'turn-smart-turn-v3', component: 'turn', modes: ['local', 'api'], label: 'Smart Turn v3.2（句末判断）',
    description_zh: '判断你一句话是不是说完了，决定她什么时候接话。约 8 MB，CPU 运行。',
    repo: 'pipecat-ai/smart-turn-v3', revision: 'f766f81d3cfdf7737ac64aad813d91bbfd56bf93',
    include: ['smart-turn-v3.2-cpu.onnx'], license: 'bsd-2-clause', vram_gb: 0, requires: [], required: true, tier: 0,
  },
  {
    id: 'asr-qwen3-0.6b', component: 'asr', modes: ['local'], label: 'Qwen3-ASR 0.6B（语音识别，轻量）',
    description_zh: '日语、中文、英语语音识别，较小的本地识别模型。',
    repo: 'Qwen/Qwen3-ASR-0.6B', revision: '5eb144179a02acc5e5ba31e748d22b0cf3e303b0',
    include: ['chat_template.json', 'config.json', 'generation_config.json', 'merges.txt', 'model.safetensors', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json'],
    license: 'apache-2.0', vram_gb: 2, requires: [], required: false, tier: 20,
  },
  {
    id: 'asr-qwen3-1.7b', component: 'asr', modes: ['local'], label: 'Qwen3-ASR 1.7B（语音识别，更准）',
    description_zh: '较大的本地识别模型，权重约 4.4 GiB。',
    repo: 'Qwen/Qwen3-ASR-1.7B', revision: '7278e1e70fe206f11671096ffdd38061171dd6e5',
    include: ['chat_template.json', 'config.json', 'generation_config.json', 'merges.txt', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json'],
    license: 'apache-2.0', vram_gb: 4.5, requires: [], required: false, tier: 32,
  },
  {
    id: 'llm-qwen3-4b-q4km', component: 'llm', modes: ['local'], label: 'Qwen3 4B（Q4_K_M 量化）',
    description_zh: '较小的文本对话模型，适合先试运行。',
    repo: 'Qwen/Qwen3-4B-GGUF', revision: 'bc640142c66e1fdd12af0bd68f40445458f3869b',
    include: ['Qwen3-4B-Q4_K_M.gguf', 'LICENSE'], license: 'apache-2.0', vram_gb: 3.5, requires: [], required: false, tier: 20,
  },
  {
    id: 'llm-qwen3-8b-q4km', component: 'llm', modes: ['local'], label: 'Qwen3 8B（Q4_K_M 量化）',
    description_zh: '中档文本对话模型，权重约 4.7 GiB。',
    repo: 'Qwen/Qwen3-8B-GGUF', revision: '7c41481f57cb95916b40956ab2f0b139b296d974',
    include: ['Qwen3-8B-Q4_K_M.gguf', 'LICENSE'], license: 'apache-2.0', vram_gb: 6.5, requires: [], required: false, tier: 24,
  },
  {
    id: 'llm-qwen3-14b-q4km', component: 'llm', modes: ['local'], label: 'Qwen3 14B（Q4_K_M 量化）',
    description_zh: '较大的文本对话模型，权重约 8.4 GiB。',
    repo: 'Qwen/Qwen3-14B-GGUF', revision: '530227a7d994db8eca5ab5ced2fb692b614357fd',
    include: ['Qwen3-14B-Q4_K_M.gguf', 'LICENSE'], license: 'apache-2.0', vram_gb: 11, requires: [], required: false, tier: 32,
  },
  ...[
    ['ud-q2-k-xl', 'UD-Q2_K_XL', 12, 16],
    ['ud-q4-k-m', 'UD-Q4_K_M', 18, 24],
    ['ud-q5-k-m', 'UD-Q5_K_M', 21, 24],
    ['q8-0', 'Q8_0', 30, 32],
  ].map(([id, quantization, vram, tier]) => ({
    id: `llm-qwen38-27b-${id}`, component: 'llm', modes: ['local'], label: `Qwen3.8-27B · ${quantization}`,
    description_zh: 'Unsloth 发布的文本 GGUF 量化，可在 llama.cpp 中运行。', repo: 'unsloth/Qwen3.8-27B-GGUF',
    revision: '4af51b3542f775b0a8e4b310bfb3f17e01c306c9', include: [`Qwen3.8-27B-${quantization}.gguf`],
    license: 'apache-2.0', vram_gb: vram, requires: [], required: false, tier,
  })),
  {
    id: 'tts-s2pro-base', component: 'tts', modes: ['local'], label: 'Fish Audio S2-Pro（TTS 底座和编解码器）',
    description_zh: 'Alice-TTS 的底座模型和音频编解码器，约 11 GB（bf16）。',
    repo: 'fishaudio/s2-pro', revision: '1de9996b6be38b745688de084d87a5633f714e4e',
    include: ['LICENSE.md', 'chat_template.jinja', 'codec.pth', 'config.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json'],
    license: 'fish-audio-research', vram_gb: 11, requires: [], required: false, tier: 20, hidden: true,
  },
  {
    id: 'tts-alice-v1', component: 'tts', modes: ['local'], label: 'Alice-TTS V1（日语，带情感）',
    description_zh: '日语情感 TTS，与所需底座合计下载约 10.6 GiB。',
    repo: 'kkcc-x/Alice-TTS', revision: process.env.ALICE_TTS_REVISION ?? '',
    include: ['config.json', 'LICENSE.md', 'NOTICE', 'model/adapter.safetensors', 'model/config.json', 'model/intensity.safetensors', 'model/lora.safetensors'],
    license: 'fish-audio-research', vram_gb: 22, requires: ['tts-s2pro-base'], required: false, tier: 20,
  },
];

async function getJson(url) {
  const res = await fetch(url, { headers: { accept: 'application/json', 'user-agent': 'alice-desktop-catalog-builder' } });
  if (!res.ok) return { status: res.status, body: null };
  return { status: res.status, body: await res.json() };
}

async function sha256Url(url) {
  const res = await fetch(url, { headers: { 'user-agent': 'alice-desktop-catalog-builder' } });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  return { size: buf.length, sha256: createHash('sha256').update(buf).digest('hex') };
}

function sha256File(p) {
  return new Promise((ok, fail) => {
    const h = createHash('sha256');
    createReadStream(p).on('data', (d) => h.update(d)).on('end', () => ok(h.digest('hex'))).on('error', fail);
  });
}

async function fromApi(spec) {
  const { status, body } = await getJson(`https://huggingface.co/api/models/${spec.repo}/revision/${spec.revision}?blobs=true`);
  if (!body) return { status };
  if (body.sha !== spec.revision) throw new Error(`${spec.repo}: API answered revision ${body.sha}, wanted ${spec.revision}`);
  const sib = new Map(body.siblings.map((s) => [s.rfilename, s]));
  const files = [];
  for (const path of spec.include) {
    const s = sib.get(path);
    if (!s) throw new Error(`${spec.repo}@${spec.revision}: no file ${path}`);
    if (s.lfs?.sha256) {
      files.push({ path, size: s.lfs.size ?? s.size, sha256: s.lfs.sha256 });
    } else {
      if (s.size > MAX_HASH_DOWNLOAD) throw new Error(`${path} is large and not LFS`);
      const h = await sha256Url(`https://huggingface.co/${spec.repo}/resolve/${spec.revision}/${path}`);
      if (h.size !== s.size) throw new Error(`${path}: size ${h.size} != API ${s.size}`);
      files.push({ path, size: s.size, sha256: h.sha256 });
    }
  }
  return { status, files, gated: body.gated };
}

async function fromLocal(spec) {
  if (!LOCAL) return null;
  const snap = join(LOCAL, `models--${spec.repo.replace('/', '--')}`, 'snapshots', spec.revision);
  if (!existsSync(snap)) return null;
  const files = [];
  for (const path of spec.include) {
    const p = join(snap, path);
    if (!existsSync(p)) throw new Error(`${spec.repo}@${spec.revision}: local snapshot lacks ${path}`);
    files.push({ path, size: statSync(p).size, sha256: await sha256File(p) });
  }
  return files;
}

const models = [];
for (const s of SPEC) {
  process.stdout.write(`${s.id} ... `);
  let entry;
  if (!/^[0-9a-f]{40}$/.test(s.revision)) throw new Error('Set ALICE_TTS_REVISION to a verified 40-character commit before rebuilding the catalog');
  const api = await fromApi(s);
  const base = {
    id: s.id, component: s.component, modes: s.modes, label: s.label, description_zh: s.description_zh,
    repo: s.repo, revision: s.revision, license: s.license, vram_gb: s.vram_gb, requires: s.requires,
    required: s.required, tier_min_vram_gb: s.tier, ...(s.hidden ? { hidden: true } : {}),
  };
  if (api.files) {
    entry = { ...base, files: api.files, verified: true, verified_by: 'hf-api', access: api.gated ? 'gated' : 'public' };
  } else {
    const local = await fromLocal(s);
    if (local) {
      entry = {
        ...base, files: local, verified: true, verified_by: 'local-cache', access: 'private',
        notes: `HF API answered ${api.status} anonymously; sizes and hashes come from a local snapshot of the pinned revision. Downloading needs an HF token with access to the repository.`,
      };
    } else {
      entry = {
        ...base, files: s.include.map((path) => ({ path, size: 0, sha256: '' })), verified: false, verified_by: 'none', access: 'private',
        notes: `HF API answered ${api.status}; no local snapshot to read sizes / hashes from.`,
      };
    }
  }
  models.push(entry);
  console.log(`${entry.verified_by} ${entry.files.length} files ${(entry.files.reduce((n, f) => n + f.size, 0) / 1e6).toFixed(1)} MB`);
}

const prev = existsSync(OUT) ? JSON.parse(readFileSync(OUT, 'utf8')) : null;
const catalog = {
  schema: 1,
  version: '2026.11.23',
  generated: prev && JSON.stringify(prev.models) === JSON.stringify(models) ? prev.generated : new Date().toISOString(),
  licenses: LICENSES,
  models,
};
writeFileSync(OUT, JSON.stringify(catalog, null, 1) + '\n');
console.log(`wrote ${OUT}`);
