// JSON Schema (draft 2020-12) of config.json, written for people and AI agents that configure the app by editing the
// file instead of clicking through the wizard. Built from the same constants as sanitizeConfig (config.ts), so the
// allowed values cannot drift apart; resources/config.schema.json is this object, kept in sync by a unit test
// (ALICE_WRITE_SCHEMA=1 npx vitest run test/unit/config-schema.test.ts rewrites it).
// The runtime check (config-check.ts) validates config.json against this same object.

import {
  CONFIG_VERSION,
  DEFAULT_SERVER_URL,
  DEFAULT_SHORTCUTS,
  IMPORTABLE_SECRETS,
  INPUT_LANGS,
  MODES,
  PET_DEFAULT,
  PET_MAX,
  PET_MIN,
  POLICIES,
  REPLY_LANGS,
  SOURCES,
  STR_MAX,
  THEMES,
  UI_LANGUAGES,
  USER_ID_RE,
} from './config';
import { AUDIO_WIRE, DEFAULT_AUDIO, MAX_BUFFER_MS, CHUNK_EXPLANATION } from './audio';
import { TOOL_SPECS } from './tools-spec';

export type JsonType = 'object' | 'array' | 'string' | 'boolean' | 'integer' | 'number' | 'null';

/** The subset of JSON Schema used here (and understood by the validator in config-check.ts). */
export interface SchemaNode {
  $schema?: string;
  $id?: string;
  title?: string;
  description?: string;
  type?: JsonType | JsonType[];
  enum?: unknown[];
  default?: unknown;
  examples?: unknown[];
  minimum?: number;
  maximum?: number;
  minLength?: number;
  maxLength?: number;
  pattern?: string;
  properties?: Record<string, SchemaNode>;
  additionalProperties?: boolean | SchemaNode;
  items?: SchemaNode;
  maxItems?: number;
  uniqueItems?: boolean;
  /** this field is maintained by the app: an agent should not write it (validated, never required) */
  'x-managed'?: boolean;
  /** this field only matters in a mode that is not wired up yet (local / api) */
  'x-unused-in-this-version'?: boolean;
}

const str = (description: string, maxLength: number, extra: Partial<SchemaNode> = {}): SchemaNode => ({ type: 'string', maxLength, description, ...extra });
const bool = (description: string, def: boolean, extra: Partial<SchemaNode> = {}): SchemaNode => ({ type: 'boolean', default: def, description, ...extra });

const TOOL_ZH: Record<string, string> = {
  desktop_open_url: '用默认浏览器打开 http / https 网址',
  desktop_open_app: '按名字打开电脑上的应用（开始菜单里找；多个匹配时她会问你选哪个）',
  desktop_open_folder: '打开下载 / 文档 / 桌面 / 图片 / 音乐 / 视频文件夹',
  desktop_media: '播放 / 暂停、上一首 / 下一首、音量、静音（媒体键）',
  desktop_notify: '弹系统通知',
  desktop_reminder: '设 / 列出 / 取消提醒（程序开着时到点弹通知）',
  desktop_clipboard_read: '读剪贴板里的文字（最多 2000 字）',
  desktop_clipboard_write: '往剪贴板写文字',
  desktop_system_info: '读系统、时间、电量、屏幕数、内存（不含个人信息）',
  desktop_find_files: '在桌面 / 文档 / 下载里按文件名找文件（最多 20 条）',
};

const POLICY_ZH = 'allow = 允许（直接执行）；ask = 每次问我（弹确认卡片，15 秒不回答算拒绝）；off = 关闭（不告诉服务器有这个工具）';

function endpoint(label: string, voice: boolean): SchemaNode {
  return {
    type: 'object',
    description: `只用 API 方式的 ${label} 接口。可单独测试接口，桌面端暂未集成此模式的整套语音引擎。Key 写在顶层 secrets 里。`,
    additionalProperties: false,
    properties: {
      provider: str('服务商名字（例如 openai、deepseek）', STR_MAX.provider),
      baseUrl: str('接口地址（OpenAI 兼容的 /v1 地址）', STR_MAX.url),
      model: str('模型名', STR_MAX.model),
      hasKey: bool('程序维护：是否已保存这个接口的 Key。不用写。', false, { 'x-managed': true }),
      voice: str(voice ? 'TTS 音色名（OpenAI）' : '只给 TTS 用，这里留空', STR_MAX.voice),
      referenceId: str(voice ? 'TTS 参考音色 id（Fish Audio）' : '只给 TTS 用，这里留空', STR_MAX.voice),
    },
  };
}

function agentBackendNode(label: string, enabled = true): SchemaNode {
  return {
    type: 'object',
    additionalProperties: false,
    description: `${label} 本机 ACP 代理配置。`,
    properties: {
      enabled: bool(`允许通过 ACP 调用本机 ${label}。`, enabled),
      command: str('可选：显式指定可执行文件绝对路径（留空则从 PATH 查找已安装二进制；绝不自动 npx 下载）。', STR_MAX.url, { default: '' }),
      args: { type: 'array', maxItems: 32, items: { type: 'string', maxLength: 512 }, description: '可选：附加启动参数。' },
    },
  };
}

export function configJsonSchema(): SchemaNode {
  const toolProps: Record<string, SchemaNode> = {};
  for (const t of TOOL_SPECS) {
    const where = t.platforms.length === 1 && t.platforms[0] === 'win32' ? '只在 Windows 上可用。' : '';
    toolProps[t.name] = {
      type: 'string',
      enum: [...POLICIES],
      default: t.defaultPolicy,
      description: `${TOOL_ZH[t.name] ?? t.name}。${where}默认 ${t.defaultPolicy}。`,
    };
  }

  const secretProps: Record<string, SchemaNode> = {};
  const secretText: Record<string, string> = {
    'server.password': '服务器的访问密码（向用户要，不要自己编）。',
    'api.llm.key': '只用 API 方式的对话密钥。先在连接设置中测试，再到工作台聊天。',
    'api.asr.key': '只用 API 方式的语音识别 Key（用于单项接口测试）。',
    'api.tts.key': '只用 API 方式的语音合成 Key（用于单项接口测试）。',
    'models.hfToken': 'Hugging Face 令牌，仅在有权限的模型仓库下载时填写。',
  };
  for (const s of IMPORTABLE_SECRETS) {
    secretProps[s.key] = {
      type: ['string', 'null'],
      minLength: 1,
      description: `${secretText[s.key]}null = 删除已经保存的值。`,
    };
  }

  return {
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    title: 'ALICE 桌面端 config.json',
    description:
      'Windows 配置目录为 %APPDATA%\\ALICE，macOS 为 ~/Library/Application Support/ALICE。支持配置文件热更新；独立 --check-config 需先退出应用，检查同目录 logs/config-status.json。',
    type: 'object',
    additionalProperties: false,
    properties: {
      $schema: { type: 'string', description: '可选：指向这份 schema 的路径，程序忽略它。' },
      version: {
        type: 'integer',
        minimum: 1,
        default: CONFIG_VERSION,
        description: `配置格式版本，现在是 ${CONFIG_VERSION}。可以不写（不写就按 ${CONFIG_VERSION} 读）。`,
      },
      setupComplete: bool('true = 已经配好：启动后直接显示桌宠，不进初始化向导。写好配置后设成 true。', false),
      setupStep: { type: 'integer', minimum: 0, maximum: 16, default: 0, description: '程序维护：向导走到第几步。不用写。', 'x-managed': true },
      mode: {
        type: ['string', 'null'],
        enum: [...MODES, null],
        default: 'server',
        description:
          '使用方式：server = 连接全双工服务器；local = 本机文本试跑；api = 流式对话，可配合 Windows 听写和朗读；null = 还没选（会进向导）。',
      },
      userId: {
        type: 'string',
        pattern: USER_ID_RE.source,
        description: '这台电脑的随机 id（服务器上的记忆按它归属）。不用写，第一次启动时程序生成并写回。想在新电脑上接着用旧记忆时，才把旧电脑的值抄过来。',
        'x-managed': true,
      },
      server: {
        type: 'object',
        additionalProperties: false,
        description: '连接服务器方式的设置。密码不写在这里，写在顶层 secrets 的 "server.password"。',
        properties: {
          url: str(
            '服务器地址，例如 "http://127.0.0.1:18880" 或 "http://127.0.0.1:18880"。只用到 协议 + 主机 + 端口，路径会被忽略；地址里不能带用户名和密码。没写 http(s):// 时，局域网地址按 http，其他按 https。',
            STR_MAX.url,
            { default: DEFAULT_SERVER_URL },
          ),
          live: bool('本机 ALICE Live，使用独立的临时语音服务。', false, { 'x-managed': true }),
          hasPassword: bool('程序维护：是否已保存服务器密码。不用写（程序按实际情况改）。', false, { 'x-managed': true }),
          last: {
            type: ['object', 'null'],
            description: '程序维护：上一次「测试连接」的摘要。不用写。',
            'x-managed': true,
            additionalProperties: false,
            properties: {
              checkedAt: { type: 'string', maxLength: STR_MAX.url },
              protocol: { type: ['string', 'null'] },
              features: { type: 'array', maxItems: 32, items: { type: 'string' } },
              brains: { type: 'integer', minimum: 0, maximum: 1000 },
              personas: { type: 'integer', minimum: 0, maximum: 1000 },
              instanceId: { type: ['string', 'null'] },
            },
          },
        },
      },
      audio: {
        type: 'object',
        additionalProperties: false,
        description: '麦克风、播放缓冲和 v0 音频协议。协议数值是兼容性断言，通常可省略。',
        properties: {
          inputSampleRate: { type: 'integer', enum: [AUDIO_WIRE.inputSampleRate], default: AUDIO_WIRE.inputSampleRate, description: CHUNK_EXPLANATION },
          inputFrameMs: { type: 'integer', enum: [AUDIO_WIRE.inputFrameMs], default: AUDIO_WIRE.inputFrameMs, description: CHUNK_EXPLANATION },
          inputChunkSamples: { type: 'integer', enum: [AUDIO_WIRE.inputChunkSamples], default: AUDIO_WIRE.inputChunkSamples, description: CHUNK_EXPLANATION },
          outputSampleRate: { type: 'integer', enum: [AUDIO_WIRE.outputSampleRate], default: AUDIO_WIRE.outputSampleRate, description: '下行 PCM16 在源采样率 44100 Hz 下计算播放和打断位置。' },
          echoCancellation: bool('麦克风回声消除。使用扬声器时建议打开，防止角色听到自己的回复。', DEFAULT_AUDIO.echoCancellation),
          noiseSuppression: bool('麦克风降噪。环境嘈杂时建议打开；安静环境下可关闭以保留轻声。', DEFAULT_AUDIO.noiseSuppression),
          autoGainControl: bool('麦克风自动增益。音量忽大忽小时可打开，可能同时放大背景声。', DEFAULT_AUDIO.autoGainControl),
          prebufferMs: { type: 'integer', minimum: 0, maximum: MAX_BUFFER_MS, default: DEFAULT_AUDIO.prebufferMs, description: '首次播放前预缓冲毫秒数。默认立即开口，调大可减少网络抖动造成的断音，但会增加首音延迟。' },
          rebufferMs: { type: 'integer', minimum: 0, maximum: MAX_BUFFER_MS, default: DEFAULT_AUDIO.rebufferMs, description: '播放耗尽后重新积攒的音频毫秒数。调大会延后恢复，同时减少反复停顿。' },
        },
      },
      conversation: {
        type: 'object',
        additionalProperties: false,
        description: '对话设置（连接服务器方式）。',
        properties: {
          replyLanguage: {
            type: 'string',
            enum: [...REPLY_LANGS],
            default: '',
            description: '她用什么语言回答：zh = 中文，ja = 日语，en = 英语，"" = 跟随服务器默认（一般是日语）。',
          },
          inputLanguage: {
            type: 'string',
            enum: [...INPUT_LANGS],
            default: '',
            description: '你说话用什么语言（帮服务器听写）：auto = 自动识别，ja = 日语，zh = 中文，en = 英语，"" = 跟随服务器默认。',
          },
          personaId: str('人格 id（服务器上的人格卡）。"" = 服务器默认。能用的 id 见 --check-config 写出的 config-status.json 的 connection.personas。', STR_MAX.id, { default: '' }),
          brain: str('大脑（模型）id，例如 "qwen38"。"" = 服务器默认。能用的 id 见 config-status.json 的 connection.brains。', STR_MAX.id, { default: '' }),
          ttsEmotion: bool('请求带情绪的语音合成，角色跟随服务器返回的情绪标签。', true),
          translate: bool('她说日语 / 英语时，在字幕下面显示中文译文（只显示，不念）。', true),
        },
      },
      pet: {
        type: 'object',
        additionalProperties: false,
        description: '桌宠（角色窗口）。',
        properties: {
          width: {
            type: 'integer',
            minimum: PET_MIN.width,
            maximum: PET_MAX.width,
            default: PET_DEFAULT.width,
            description: `宽（像素）。界面上的「小 / 中 / 大」= 260×360 / ${PET_DEFAULT.width}×${PET_DEFAULT.height} / 400×550。`,
          },
          height: { type: 'integer', minimum: PET_MIN.height, maximum: PET_MAX.height, default: PET_DEFAULT.height, description: '高（像素）。' },
          x: { type: ['integer', 'null'], default: null, description: '窗口位置（屏幕坐标）；null = 自动放到屏幕右下角。一般不用写。' },
          y: { type: ['integer', 'null'], default: null, description: '同上。' },
          alwaysOnTop: bool('总在最前。', true),
          clickThrough: bool('鼠标穿透：点击穿过角色落到后面的窗口（把鼠标移到角色上，工具条仍然能点）。', false),
          visible: bool('启动时显示角色。', true),
        },
      },
      general: {
        type: 'object',
        additionalProperties: false,
        description: '通用设置。',
        properties: {
          launchAtLogin: bool('开机自动启动。', false),
          theme: { type: 'string', enum: [...THEMES], default: 'system', description: '界面主题：system = 跟随系统，light = 浅色，dark = 深色。' },
          muted: bool('麦克风静音（启动时就是关着的）。', false),
          language: { type: ['string', 'null'], enum: [...UI_LANGUAGES, null], default: null, description: '界面语言：zh / ja / en。null = 首次进入时选择。与语音输入和回复语言独立。' },
        },
      },
      tools: {
        type: 'object',
        additionalProperties: false,
        description: '电脑操作（客户端工具）。服务器支持时，大脑可以调用这台电脑上的这些工具。',
        properties: {
          policies: {
            type: 'object',
            additionalProperties: false,
            description: `每个工具的策略。${POLICY_ZH}。只写要改的工具，其余用默认值。没有用户明确要求时，不要把 ask 的工具改成 allow。`,
            properties: toolProps,
          },
        },
      },
      shortcuts: {
        type: 'object',
        additionalProperties: false,
        description:
          '全局快捷键，Electron 写法，例如 "Alt+Shift+X"、"Ctrl+Alt+M"：要有一个 Ctrl / Alt / Super 之类的修饰键，单独一个键（例如 "F9"）或只配 Shift 都不行。被别的程序占用的快捷键不会生效（--check-config 会在 config-status.json 里给 warning）。',
        properties: {
          togglePet: str('显示 / 隐藏角色。', STR_MAX.shortcut, { default: DEFAULT_SHORTCUTS.togglePet }),
          toggleMute: str('麦克风静音 / 取消静音。', STR_MAX.shortcut, { default: DEFAULT_SHORTCUTS.toggleMute }),
          interrupt: str('打断她正在说的话。', STR_MAX.shortcut, { default: DEFAULT_SHORTCUTS.interrupt }),
        },
      },
      models: {
        type: 'object',
        additionalProperties: false,
        description: '模型选择、许可与下载位置。可下载并校验模型，独立本机语音引擎尚未集成。',
        properties: {
          autoDownload: bool('在 local 模式下自动下载明确选择的模型及依赖。默认关闭。需接受的许可尚未确认或剩余空间不足时，下载不会启动。', false),
          dir: str('模型目录；"" = <userData>\\models。', STR_MAX.url),
          source: { type: 'string', enum: [...SOURCES], default: 'hf', description: '下载源：hf = Hugging Face，hf-mirror = hf-mirror.com（国内），custom = 自定义地址（customBase）。' },
          customBase: str('自定义下载地址（source = custom 时用）。', STR_MAX.url),
          hasHfToken: bool('程序维护：是否已保存 HF token。不用写。', false, { 'x-managed': true }),
          selected: {
            type: 'object',
            additionalProperties: false,
            description: '选中的模型 id（本机运行方式用）。',
            properties: {
              asr: str('听写模型 id', STR_MAX.selected),
              llm: str('大脑模型 id', STR_MAX.selected),
              tts: str('语音合成模型 id', STR_MAX.selected),
            },
          },
          acceptedLicenses: { type: 'array', items: { type: 'string' }, maxItems: 64, uniqueItems: true, description: '已经同意的模型许可证 id。' },
        },
      },
      api: {
        type: 'object',
        additionalProperties: false,
        description: '对话大脑用于工作台流式聊天。转写与合成接口可选，仅作单项测试。',
        properties: { llm: endpoint('LLM', false), asr: endpoint('语音识别', false), tts: endpoint('语音合成', true) },
      },
      agents: {
        type: 'object',
        additionalProperties: false,
        description: '本机后台编码/调研代理（ACP：Claude Code / Codex / AGY / DeepSeek / WorkBuddy / Custom），默认关闭，需显式配置允许访问的工作区目录白名单。',
        properties: {
          trustedServer: str('仅授权这个服务器，必须与 server.url 一致。', STR_MAX.url, { default: '' }),
          enabled: bool('启用本机 ACP 后台代理（默认关）。', false),
          workspaces: {
            type: 'array',
            maxItems: 32,
            uniqueItems: true,
            items: { type: 'string', maxLength: STR_MAX.url },
            description: '允许本机 ACP 代理访问的工作区目录绝对路径白名单（为空时拒绝所有会话）。',
          },
          computerUse: bool('仅限 Windows 本机 Live，Codex 每次操作桌面前需单独确认。', false),
          requireSubscription: bool('仅允许订阅登录账号，拒绝 API Key 计费后端（默认开）。', true),
          backends: {
            type: 'object',
            additionalProperties: false,
            description: '各后台代理覆盖配置。',
            properties: {
              claude: agentBackendNode('Claude Code'),
              codex: agentBackendNode('Codex'),
              agy: agentBackendNode('Antigravity (AGY)'),
              deepseek: agentBackendNode('DeepSeek Harness', false),
              workbuddy: agentBackendNode('WorkBuddy Code', false),
              custom: agentBackendNode('Custom ACP', false),
            },
          },
        },
      },
      logging: {
        type: 'object',
        additionalProperties: false,
        description: '日志。',
        properties: {
          logTranscript: bool('在本机 session 日志里记录对话文字（你说的话和她的回复）。默认关。', false),
          uploadToServer: bool(
            '开发调试：把详细日志自动发到服务器。记录对话文字、每句话的时间（她什么时候开始说、播了多久、被打断用了多久）、麦克风实际生效的设置、停止键和报错，写进本机 session 日志，并发到你连的这台服务器（POST /api/devlog，只发给这一台，不带密码）。打开时对话文字也一起记，不用再开 logTranscript。服务器不支持时只记在本机。默认关闭。',
            false,
          ),
        },
      },
      secrets: {
        type: 'object',
        additionalProperties: false,
        description:
          '密钥，键是带点的完整名字（不要写成嵌套对象）。只写这一次：程序读取配置或运行 --check-config 时，会把它们加密保存（Windows DPAPI 或 macOS 钥匙串，存入 secrets.json）并从 config.json 里删掉。不要把密钥写到别的字段或别的文件里，不要改 secrets.json。',
        properties: secretProps,
      },
    },
  };
}
