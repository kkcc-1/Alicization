"""earfix: recover proper nouns and jargon the ear (ASR) misheard.

Library parts only; nothing here is wired into the controller. internal architecture.

- reading:  text (ja / zh / en / ko) -> one coarse phone alphabet, so readings compare across languages
- lexicon:  term entries (surface, readings, variants, aliases = known mishearings) and layered views
- match:    find_candidates(text, lexicon): alias hits, then phonetically close windows
- note:     render_note (hint for the brain) and apply_rewrite
- choose:   Chooser protocol + a local OpenAI-compatible single-token chooser
- curate:   background extraction of terms and alias pairs from recent turns
"""
