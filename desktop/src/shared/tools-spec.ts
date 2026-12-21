// The desktop tools offered to the server-side brain (client tools v1). Descriptions are English and written for the
// model: short, when to use it, what the parameters mean. Every tool has a fixed purpose; there is no arbitrary
// command execution. Platform support lives here (one table) so enabling a tool on macOS later is a one-line change.

import type { ToolPolicy } from './config';

/** process.platform values (kept as a plain union so the renderer does not need node types) */
export type OsPlatform = 'win32' | 'darwin' | 'linux' | (string & {});

export type JsonSchema = {
  type: 'object';
  properties: Record<string, Record<string, unknown>>;
  required?: string[];
  additionalProperties?: boolean;
};

export interface ToolSpec {
  name: string;
  description: string;
  parameters: JsonSchema;
  /** client-side timeout announced to the server (1-60 s); confirmation dialogs need the headroom */
  timeoutS: number;
  defaultPolicy: ToolPolicy;
  /** process.platform values where the tool works; others answer `unavailable` */
  platforms: ReadonlyArray<OsPlatform>;
}

const ALL: ReadonlyArray<OsPlatform> = ['win32', 'darwin', 'linux'];
const WIN: ReadonlyArray<OsPlatform> = ['win32'];

export const KNOWN_FOLDERS = ['downloads', 'documents', 'desktop', 'pictures', 'music', 'videos'] as const;
export type KnownFolder = (typeof KNOWN_FOLDERS)[number];

export const MEDIA_ACTIONS = ['play_pause', 'next', 'previous', 'volume_up', 'volume_down', 'mute'] as const;
export type MediaAction = (typeof MEDIA_ACTIONS)[number];

export const TOOL_SPECS: ToolSpec[] = [
  {
    name: 'desktop_open_url',
    description:
      "Open a web page in the user's default browser on their own computer. Use when the user asks to open or show a website. Only http(s) URLs.",
    parameters: {
      type: 'object',
      properties: { url: { type: 'string', description: 'Absolute http:// or https:// URL.' } },
      required: ['url'],
      additionalProperties: false,
    },
    timeoutS: 20,
    defaultPolicy: 'allow',
    platforms: ALL,
  },
  {
    name: 'desktop_open_app',
    description:
      "Launch an installed application on the user's Windows PC by its name (e.g. 'Notepad', 'メモ帳', '微信', 'Calculator', 'Settings'). The PC looks it up in the Start menu. If several apps match, the result lists `candidates`: ask the user which one, then call again with the exact name. Never claim it opened unless status is ok.",
    parameters: {
      type: 'object',
      properties: { name: { type: 'string', description: 'App name as the user said it, in any language.' } },
      required: ['name'],
      additionalProperties: false,
    },
    timeoutS: 30,
    defaultPolicy: 'ask',
    platforms: WIN,
  },
  {
    name: 'desktop_open_folder',
    description:
      "Open one of the user's standard folders in the file manager: downloads, documents, desktop, pictures, music or videos. No other paths.",
    parameters: {
      type: 'object',
      properties: { folder: { type: 'string', enum: [...KNOWN_FOLDERS], description: 'Which standard folder.' } },
      required: ['folder'],
      additionalProperties: false,
    },
    timeoutS: 20,
    defaultPolicy: 'allow',
    platforms: ALL,
  },
  {
    name: 'desktop_media',
    description:
      "Control media playback / volume on the user's PC like the keyboard media keys: play_pause, next, previous, volume_up, volume_down, mute (toggles). `steps` repeats volume_up / volume_down (1-10, default 2).",
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: [...MEDIA_ACTIONS], description: 'Media key to press.' },
        steps: { type: 'integer', minimum: 1, maximum: 10, description: 'Repeats for volume_up / volume_down.' },
      },
      required: ['action'],
      additionalProperties: false,
    },
    timeoutS: 20,
    defaultPolicy: 'allow',
    platforms: WIN,
  },
  {
    name: 'desktop_notify',
    description:
      "Show a system notification on the user's computer right now (title + short text). For something later, use desktop_reminder instead.",
    parameters: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Short title (≤ 60 chars).' },
        body: { type: 'string', description: 'Notification text (≤ 240 chars).' },
      },
      required: ['body'],
      additionalProperties: false,
    },
    timeoutS: 20,
    defaultPolicy: 'allow',
    platforms: ALL,
  },
  {
    name: 'desktop_reminder',
    description:
      "Reminders shown as system notifications on the user's computer (only while the app is running). action=set needs text plus in_minutes (from now) or at ('HH:MM' today/tomorrow, or ISO 8601). action=list returns pending ones; action=cancel needs id.",
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['set', 'list', 'cancel'] },
        text: { type: 'string', description: 'What to remind (set).' },
        in_minutes: { type: 'number', minimum: 0.1, maximum: 10080, description: 'Minutes from now (set).' },
        at: { type: 'string', description: "'HH:MM' local time or ISO 8601 (set)." },
        id: { type: 'string', description: 'Reminder id (cancel).' },
      },
      required: ['action'],
      additionalProperties: false,
    },
    timeoutS: 20,
    defaultPolicy: 'allow',
    platforms: ALL,
  },
  {
    name: 'desktop_clipboard_read',
    description:
      "Read the text currently on the user's clipboard (first 2000 characters). Use only when the user refers to something they copied.",
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    timeoutS: 30,
    defaultPolicy: 'ask',
    platforms: ALL,
  },
  {
    name: 'desktop_clipboard_write',
    description: "Put text on the user's clipboard so they can paste it (e.g. a translation, an address).",
    parameters: {
      type: 'object',
      properties: { text: { type: 'string', description: 'Text to copy (≤ 10000 chars).' } },
      required: ['text'],
      additionalProperties: false,
    },
    timeoutS: 30,
    defaultPolicy: 'ask',
    platforms: ALL,
  },
  {
    name: 'desktop_system_info',
    description:
      "Facts about the user's computer: OS, local time and time zone, battery level and charging, number of screens, memory. No personal data.",
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    timeoutS: 20,
    defaultPolicy: 'allow',
    platforms: ALL,
  },
  {
    name: 'desktop_find_files',
    description:
      "Find files by name in the user's Desktop, Documents and Downloads folders (up to 20 results: file name and which folder). Does not read file contents.",
    parameters: {
      type: 'object',
      properties: { query: { type: 'string', description: 'Part of the file name.' } },
      required: ['query'],
      additionalProperties: false,
    },
    timeoutS: 30,
    defaultPolicy: 'ask',
    platforms: WIN,
  },
];

export const TOOL_NAMES = TOOL_SPECS.map((t) => t.name);

export function toolSpec(name: string): ToolSpec | undefined {
  return TOOL_SPECS.find((t) => t.name === name);
}

/**
 * The tools offered to the brain: every tool the user has not turned off. Tools this OS cannot run are declared too,
 * so the brain can try and learn from the `unavailable` result (with its reason) that this computer cannot do it,
 * instead of not knowing the ability exists (task book §7: "其余返回 unavailable 并说明原因").
 */
export function toolsToDeclare(policies: Record<string, ToolPolicy>): ToolSpec[] {
  return TOOL_SPECS.filter((s) => (policies[s.name] ?? s.defaultPolicy) !== 'off');
}

export function defaultPolicies(): Record<string, ToolPolicy> {
  return Object.fromEntries(TOOL_SPECS.map((t) => [t.name, t.defaultPolicy]));
}

export function isToolSupported(spec: ToolSpec, platform: OsPlatform): boolean {
  return spec.platforms.includes(platform);
}

/** Minimal argument check against the tool schema (types, enums, required, ranges, no extra keys). */
export function checkArguments(spec: ToolSpec, args: unknown): string | null {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return 'arguments must be an object';
  const a = args as Record<string, unknown>;
  for (const r of spec.parameters.required ?? []) {
    if (a[r] === undefined || a[r] === null || a[r] === '') return `missing argument: ${r}`;
  }
  for (const [k, v] of Object.entries(a)) {
    const p = spec.parameters.properties[k];
    if (!p) {
      if (spec.parameters.additionalProperties === false) return `unknown argument: ${k}`;
      continue;
    }
    if (v === undefined || v === null) continue;
    const t = p.type as string | undefined;
    if (t === 'string' && typeof v !== 'string') return `${k} must be a string`;
    if (t === 'number' && (typeof v !== 'number' || !Number.isFinite(v))) return `${k} must be a number`;
    if (t === 'integer' && (typeof v !== 'number' || !Number.isInteger(v))) return `${k} must be an integer`;
    if (Array.isArray(p.enum) && !(p.enum as unknown[]).includes(v)) return `${k} must be one of ${(p.enum as unknown[]).join(', ')}`;
    if (typeof v === 'number') {
      if (typeof p.minimum === 'number' && v < p.minimum) return `${k} must be ≥ ${p.minimum}`;
      if (typeof p.maximum === 'number' && v > p.maximum) return `${k} must be ≤ ${p.maximum}`;
    }
  }
  return null;
}
