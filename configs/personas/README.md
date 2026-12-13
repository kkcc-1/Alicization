# Personas (`configs/personas/`)

`PersonaCatalog` (`src/alicization/harness/prompting.py`) supports two coexisting layouts under `configs/personas/`:

1. **Flat YAML cards (built-in frozen cards)**:
   - `configs/personas/alice.yaml`
   - Loaded first and strictly win on duplicate `meta.id` so benchmark and production prompts stay byte-identical.

2. **Directory-based persona packages (`SOUL.md` + `persona.yaml`)** — recommended for new companion characters:
   ```text
   configs/personas/<persona_id>/
   ├── persona.yaml   # Structured persona-spec/v1 metadata, voice rules, catchphrases, optional companion.filler_preset
   └── SOUL.md        # Optional free-form soul/values/voice philosophy (UTF-8, <= 32 KiB, no symlink escape)
   ```

## Minimal `persona.yaml` Example

```yaml
schema: persona-spec/v1
meta:
  id: my_companion
  language: ja
identity:
  name: ミナ
  summary: 穏やかに寄り添う話し相手
  facts:
    - key: name
      text: 名前はミナ
speech:
  first_person: わたし
  politeness: polite
companion:
  filler_preset: polite  # optional: polite | casual_friend | counselor
```

When `SOUL.md` is present inside the persona directory, `brain.persona.render_system_prompt()` renders it automatically as a dedicated Soul & Values section (`【核となる人格・大切にしていること】` / `【人格灵魂与核心准则】` / `[Soul & Values]`).
