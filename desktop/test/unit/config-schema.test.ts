// resources/config.schema.json is configJsonSchema(); its enums / ranges / fields match config.ts; the default config
// and the shipped example validate. ALICE_WRITE_SCHEMA=1 rewrites the JSON file from the TypeScript source.
import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  CONFIG_VERSION,
  defaultConfig,
  IMPORTABLE_SECRETS,
  INPUT_LANGS,
  isObj,
  migrateConfig,
  MODES,
  PET_MAX,
  PET_MIN,
  POLICIES,
  REPLY_LANGS,
  sanitizeConfig,
  SOURCES,
  THEMES,
} from '@shared/config';
import { checkConfigFile, planSecretImport, validateSchema } from '@shared/config-check';
import { configJsonSchema, type SchemaNode } from '@shared/config-schema';
import { defaultPolicies, TOOL_SPECS } from '@shared/tools-spec';

const ROOT = resolve(__dirname, '..', '..');
const SCHEMA_FILE = join(ROOT, 'resources', 'config.schema.json');
const EXAMPLE_FILE = join(ROOT, 'resources', 'config.example.server.json');
const uid = () => 'desk-test0000-0000-000000000000';
const schema = configJsonSchema();
const prop = (...keys: string[]): SchemaNode => keys.reduce<SchemaNode>((n, k) => n.properties![k], schema);

describe('config.schema.json', () => {
  it('the shipped file is exactly configJsonSchema()', () => {
    const text = `${JSON.stringify(schema, null, 2)}\n`;
    if (process.env.ALICE_WRITE_SCHEMA) writeFileSync(SCHEMA_FILE, text);
    expect(readFileSync(SCHEMA_FILE, 'utf8')).toBe(text);
  });

  it('ships the complete editable baseline without assigning every install the same identity', () => {
    const defaults = defaultConfig('', defaultPolicies());
    const { userId: _generatedAtFirstLaunch, ...example } = defaults;
    const path = resolve(SCHEMA_FILE, '..', 'config.example.full.json');
    const text = JSON.stringify(example, null, 2) + '\n';
    if (process.env.ALICE_WRITE_SCHEMA) writeFileSync(path, text);
    expect(readFileSync(path, 'utf8')).toBe(text);
    expect(checkConfigFile(example, defaults).errors).toEqual([]);
  });

  it('uses only the keywords the runtime validator understands', () => {
    const allowed = new Set(['$schema', '$id', 'title', 'description', 'type', 'enum', 'default', 'examples', 'minimum', 'maximum', 'minLength', 'maxLength', 'pattern', 'properties', 'additionalProperties', 'items', 'maxItems', 'uniqueItems', 'x-managed', 'x-unused-in-this-version']);
    const walk = (n: SchemaNode, path: string) => {
      for (const k of Object.keys(n)) expect(allowed.has(k), `${path}: ${k}`).toBe(true);
      for (const [k, c] of Object.entries(n.properties ?? {})) walk(c, `${path}.${k}`);
      if (isObj(n.additionalProperties)) walk(n.additionalProperties as SchemaNode, `${path}.*`);
      if (n.items) walk(n.items, `${path}[]`);
    };
    walk(schema, '$');
  });

  it('enums and ranges are the ones sanitizeConfig uses', () => {
    expect(prop('mode').enum).toEqual([...MODES, null]);
    expect(prop('conversation', 'replyLanguage').enum).toEqual([...REPLY_LANGS]);
    expect(prop('conversation', 'inputLanguage').enum).toEqual([...INPUT_LANGS]);
    expect(prop('general', 'theme').enum).toEqual([...THEMES]);
    expect(prop('models', 'source').enum).toEqual([...SOURCES]);
    expect(prop('pet', 'width')).toMatchObject({ minimum: PET_MIN.width, maximum: PET_MAX.width });
    expect(prop('pet', 'height')).toMatchObject({ minimum: PET_MIN.height, maximum: PET_MAX.height });
    expect(prop('version').default).toBe(CONFIG_VERSION);
    const pol = prop('tools', 'policies');
    expect(Object.keys(pol.properties!)).toEqual(TOOL_SPECS.map((t) => t.name));
    for (const t of TOOL_SPECS) expect(pol.properties![t.name]).toMatchObject({ enum: [...POLICIES], default: t.defaultPolicy });
    expect(Object.keys(prop('secrets').properties!)).toEqual(IMPORTABLE_SECRETS.map((s) => s.key));
  });

  it('describes every config field and nothing else (besides $schema and secrets)', () => {
    const cfg = defaultConfig(uid(), defaultPolicies());
    const walk = (value: Record<string, unknown>, node: SchemaNode, path: string) => {
      const props = Object.keys(node.properties ?? {}).filter((k) => !(path === '' && (k === '$schema' || k === 'secrets')));
      expect(props.sort(), path || '(top)').toEqual(Object.keys(value).sort());
      for (const [k, v] of Object.entries(value)) {
        if (isObj(v) && node.properties![k].properties) walk(v, node.properties![k], path ? `${path}.${k}` : k);
      }
    };
    walk({ ...cfg, server: { ...cfg.server, last: undefined } } as unknown as Record<string, unknown>, schema, '');
    expect(Object.keys(prop('server', 'last').properties!).sort()).toEqual(['brains', 'checkedAt', 'features', 'instanceId', 'personas', 'protocol']);
  });

  it('every value the schema accepts survives sanitizeConfig unchanged', () => {
    const base = defaultConfig(uid(), defaultPolicies());
    const cases: [string[], unknown[]][] = [
      [['mode'], [...MODES, null]],
      [['conversation', 'replyLanguage'], [...REPLY_LANGS]],
      [['conversation', 'inputLanguage'], [...INPUT_LANGS]],
      [['general', 'theme'], [...THEMES]],
      [['pet', 'width'], [PET_MIN.width, PET_MAX.width, 400]],
      [['pet', 'height'], [PET_MIN.height, PET_MAX.height]],
      [['pet', 'x'], [null, -100, 1900]],
      [['setupStep'], [0, 16]],
      [['conversation', 'personaId'], ['x'.repeat(64)]],
      [['shortcuts', 'interrupt'], ['x'.repeat(64)]],
    ];
    for (const [keys, values] of cases) {
      for (const v of values) {
        const raw: Record<string, unknown> = {};
        let cur = raw;
        keys.slice(0, -1).forEach((k) => (cur = (cur[k] = {}) as Record<string, unknown>));
        cur[keys.at(-1)!] = v;
        expect(validateSchema(schema, raw), `${keys.join('.')}=${JSON.stringify(v)}`).toEqual([]);
        const out = sanitizeConfig(raw, base) as unknown as Record<string, unknown>;
        expect(keys.reduce<unknown>((o, k) => (o as Record<string, unknown>)[k], out), keys.join('.')).toEqual(v);
      }
    }
    for (const t of TOOL_SPECS) for (const p of POLICIES) expect(sanitizeConfig({ tools: { policies: { [t.name]: p } } }, base).tools.policies[t.name]).toBe(p);
  });

  it('the default config validates without a single issue', () => {
    const cfg = defaultConfig(uid(), defaultPolicies());
    expect(validateSchema(schema, cfg)).toEqual([]);
    expect(checkConfigFile(cfg, cfg)).toEqual({ errors: [], warnings: [] });
  });

  it('the shipped example validates, reads as a server / Chinese config, and its placeholders are refused', () => {
    const ex = JSON.parse(readFileSync(EXAMPLE_FILE, 'utf8')) as Record<string, unknown>;
    expect(validateSchema(schema, ex)).toEqual([]);
    const m = migrateConfig(ex, uid, defaultPolicies());
    expect(m.from).toBe(CONFIG_VERSION);
    expect(m.config).toMatchObject({ mode: 'server', setupComplete: true, conversation: { replyLanguage: 'zh', inputLanguage: 'zh' } });
    expect(checkConfigFile(ex, m.config)).toEqual({ errors: [], warnings: [] });
    const plan = planSecretImport(ex.secrets);
    expect(plan.set).toEqual([]);
    expect(plan.errors.map((e) => `${e.path}:${e.code}`)).toEqual(['secrets["server.password"]:placeholder']);
  });
});
