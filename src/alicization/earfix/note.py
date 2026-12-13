"""What the brain gets: a short note about likely mishearings (R1), or the transcript rewritten (R3 / R5)."""
from __future__ import annotations

from collections.abc import Iterable

from .match import Candidate


def surface_for(entry, lang: str | None) -> str:
    """The entry's writing for a sentence in `lang`: the surface when it is in that language, else the first
    variant whose script fits (zh: Han only, no kana; ja: has kana or is the surface), else the surface.
    Lets one concept entry (ja surface + zh variant) be written back in the sentence's own language."""
    if not lang or lang == entry.lang:
        return entry.surface
    from . import reading as R
    for v in entry.variants:
        sc = {R.char_script(c) for c in v}
        if lang == "zh" and "han" in sc and "kana" not in sc:
            return v
        if lang == "ja" and "kana" in sc:
            return v
    return entry.surface


def _reading(c: Candidate) -> str:
    rs = c.entry.readings.get("ja") or []
    return rs[0] if rs and c.entry.lang == "ja" and rs[0] != c.entry.surface else ""


def render_note(candidates: Iterable[Candidate], lang: str = "ja", *, max_items: int = 3,
                localize: bool = False) -> str:
    """One short line for the user message (empty when there is nothing to say).

    ja: （聞き取りメモ：「ありす」は「アリス（ありす）」の聞き違いかもしれません）
    zh: （听写提示：「爱丽思」可能是「爱丽丝」的误听）
    Several candidates for the same heard span are joined with か / 或. `localize=True` writes each entry in the
    note's language (`surface_for`), default off (= the entry surface, as before)."""
    sf = (lambda e: surface_for(e, lang)) if localize else (lambda e: e.surface)
    cs = list(candidates)[:max_items]
    if not cs:
        return ""
    groups: dict[tuple[int, int], list[Candidate]] = {}
    for c in cs:
        groups.setdefault(c.span, []).append(c)
    parts = []
    for span, g in groups.items():
        heard = g[0].heard
        if lang == "zh":
            alts = "或".join(f"「{sf(c.entry)}」" for c in g)
            parts.append(f"「{heard}」可能是{alts}的误听")
        else:
            alts = "か".join(f"「{sf(c.entry)}" + (f"（{_reading(c)}）" if _reading(c) else "") + "」" for c in g)
            parts.append(f"「{heard}」は{alts}の聞き違いかもしれません")
    if lang == "zh":
        return "（听写提示：" + "；".join(parts) + "）"
    return "（聞き取りメモ：" + "。".join(parts) + "）"


def apply_rewrite(text: str, choices: Iterable, lang: str | None = None) -> str:
    """Replace the chosen spans with the entry surfaces; everything outside the spans (punctuation included)
    stays as it was. `choices` holds `choose.Choice` objects (those with `.chosen` and a candidate are applied)
    or `Candidate`s (all applied). Overlapping spans: the first one in the given order wins. With `lang` the
    replacement is the entry's writing in that language (`surface_for`); default None = the entry surface."""
    edits: list[tuple[int, int, str]] = []
    for ch in choices:
        cand = getattr(ch, "candidate", ch)
        if cand is None or (hasattr(ch, "chosen") and not ch.chosen):
            continue
        s, t = cand.span
        if not (0 <= s < t <= len(text)) or text[s:t] != cand.heard:
            continue   # stale span: the text changed since matching
        if any(not (t <= a or s >= b) for a, b, _ in edits):
            continue
        edits.append((s, t, surface_for(cand.entry, lang) if lang else cand.entry.surface))
    for s, t, rep in sorted(edits, reverse=True):
        text = text[:s] + rep + text[t:]
    return text
