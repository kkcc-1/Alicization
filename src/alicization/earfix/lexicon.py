"""Term lexicon: what the user may say that the ear tends to get wrong.

An `Entry` is one term: its surface (canonical writing), language, readings per language, `variants` (other
correct writings, e.g. 爱丽丝 for アリス), `aliases` (writings the ear produced instead = known mishearings, each with
count / confidence / source), where it came from, and counts / times. `Lexicon` holds entries keyed by the
normalised surface; layers (persona, user, session) are merged into one read-only view with `Lexicon.merged`.

Readings are stored as text (kana for ja, pinyin for zh) and turned into phones lazily (`Entry.phone_readings`);
when an entry has no reading for a language, one is derived from the surface with `reading.to_phones`.
"""
from __future__ import annotations

import functools
import json
import re
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import reading as R

_PUNCT = re.compile(r"[\s　・·、。，．,.!?！？「」『』（）()\[\]【】〜~ー\-_'\"“”‘’:：;；]+")


@functools.lru_cache(maxsize=200_000)
def norm_key(text: str) -> str:
    """Normalisation used for keys and alias matching: NFKC, lower case, katakana -> hiragana, no punctuation.
    (ー is removed too, so カーニバル and カニバル collide; acceptable for a key.)"""
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in t)
    return _PUNCT.sub("", t)


def now() -> float:
    return time.time()


@dataclass
class Alias:
    """A writing the ear produced for this term (heard -> entry.surface)."""
    text: str
    count: int = 1
    confidence: float = 1.0
    source: str = "manual"           # user_correction | lookup_correction | confirm | context | manual | ...
    evidence: str = ""
    first_seen: float = field(default_factory=now)
    last_seen: float = field(default_factory=now)


@dataclass
class Entry:
    surface: str
    lang: str = "ja"
    readings: dict[str, list[str]] = field(default_factory=dict)   # lang -> ["かみさとあやか", ...] / ["ling2 hua2"]
    variants: list[str] = field(default_factory=list)
    aliases: list[Alias] = field(default_factory=list)
    category: str = ""               # person | place | org | work | character | term | ...
    source: str = "manual"           # persona | memory | assistant | lookup | curate | domain | manual
    count: int = 0
    created: float = field(default_factory=now)
    updated: float = field(default_factory=now)
    note: str = ""
    _phones: dict | None = field(default=None, repr=False, compare=False)

    @property
    def key(self) -> str:
        return norm_key(self.surface)

    def all_writings(self) -> list[str]:
        return [self.surface, *self.variants]

    def phone_readings(self, langs: Iterable[str] = ("ja", "zh", "en")) -> list[tuple[str, tuple[str, ...]]]:
        """[(lang, phones)] for every stored reading plus readings derived from the writings, deduplicated.
        Derived readings: ja for writings with kana/kanji, zh for writings with hanzi (Japanese kanji are
        converted to simplified first), en for Latin writings."""
        if self._phones is not None:
            return self._phones["all"]
        seen: set[tuple[str, ...]] = set()
        out: list[tuple[str, tuple[str, ...]]] = []

        def add(lang: str, ph: list[str]) -> None:
            t = tuple(ph)
            if t and t not in seen:
                seen.add(t)
                out.append((lang, t))

        for lang, rs in self.readings.items():
            for r in rs:
                add(lang, R.reading_phones(r, lang))
        for w in self.all_writings():
            scripts = {R.char_script(c) for c in w}
            if "kana" in scripts or ("han" in scripts and self.lang == "ja"):
                if not self.readings.get("ja"):
                    add("ja", R.to_phones(w, "ja"))
            if "han" in scripts and "kana" not in scripts and "zh" in langs and not self.readings.get("zh"):
                add("zh", R.to_phones(R.to_simplified(w), "zh"))
            if "latin" in scripts and not ({"kana", "han"} & scripts):
                add("en", R.to_phones(w, "en"))
        self._phones = {"all": out}
        return out

    def touch(self) -> None:
        self.updated = now()
        self._phones = None

    def find_alias(self, text: str) -> Alias | None:
        k = norm_key(text)
        return next((a for a in self.aliases if norm_key(a.text) == k), None)

    def add_alias(self, text: str, *, source: str = "manual", confidence: float = 1.0, evidence: str = "",
                  count: int = 1) -> Alias:
        a = self.find_alias(text)
        if a is None:
            a = Alias(text, count=count, confidence=confidence, source=source, evidence=evidence)
            self.aliases.append(a)
        else:
            a.count += count
            a.confidence = max(a.confidence, confidence)
            a.last_seen = now()
            if evidence:
                a.evidence = evidence
        self.updated = now()
        return a

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_phones", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Entry:
        d = dict(d)
        d.pop("_phones", None)
        d["aliases"] = [Alias(**a) if isinstance(a, dict) else Alias(a) for a in d.get("aliases", [])]
        return cls(**d)


class Lexicon:
    """Entries keyed by normalised surface. Mutations bump `version` so indexes can be rebuilt lazily."""

    def __init__(self, entries: Iterable[Entry] = (), *, name: str = ""):
        self.name = name
        self._e: dict[str, Entry] = {}
        self.version = 0
        self._index_cache: dict = {}
        for e in entries:
            self.put(e)

    # -- basic access
    def __len__(self) -> int:
        return len(self._e)

    def __iter__(self):
        return iter(self._e.values())

    def __contains__(self, surface: str) -> bool:
        return norm_key(surface) in self._e

    def get(self, surface: str) -> Entry | None:
        return self._e.get(norm_key(surface))

    def _bump(self) -> None:
        self.version += 1
        self._index_cache.clear()

    # -- mutation
    def put(self, e: Entry) -> Entry:
        """Insert or replace by key."""
        e._phones = None
        self._e[e.key] = e
        self._bump()
        return e

    def add(self, surface: str, *, lang: str = "ja", reading: str | None = None, reading_lang: str | None = None,
            variants: Iterable[str] = (), category: str = "", source: str = "manual", note: str = "") -> Entry:
        """Add a term or merge into the existing one (readings / variants are unioned, count += 1)."""
        e = self.get(surface)
        if e is None:
            e = Entry(surface, lang=lang, category=category, source=source, note=note)
            self._e[e.key] = e
        e.count += 1
        if reading:
            rl = reading_lang or lang
            rs = e.readings.setdefault(rl, [])
            if reading not in rs:
                rs.append(reading)
        for v in variants:
            if v and norm_key(v) != e.key and v not in e.variants:
                e.variants.append(v)
        if category and not e.category:
            e.category = category
        if note and not e.note:
            e.note = note
        e.touch()
        self._bump()
        return e

    def remove(self, surface: str) -> bool:
        ok = self._e.pop(norm_key(surface), None) is not None
        if ok:
            self._bump()
        return ok

    def update(self, surface: str, **fields) -> Entry:
        e = self.get(surface)
        if e is None:
            raise KeyError(surface)
        for k, v in fields.items():
            if not hasattr(e, k) or k.startswith("_"):
                raise AttributeError(k)
            setattr(e, k, v)
        if "surface" in fields:
            self._e = {x.key: x for x in self._e.values()}
        e.touch()
        self._bump()
        return e

    def add_alias(self, heard: str, surface: str, **kw) -> Alias:
        """Record that the ear wrote `heard` for `surface` (the entry is created if missing)."""
        e = self.get(surface) or self.add(surface, source=kw.get("source", "manual"))
        a = e.add_alias(heard, **kw)
        self._bump()
        return a

    # -- persistence
    def to_json(self) -> dict:
        return {"schema": "earfix-lexicon/v1", "name": self.name, "entries": [e.to_dict() for e in self]}

    @classmethod
    def from_json(cls, data: dict) -> Lexicon:
        if data.get("schema") not in (None, "earfix-lexicon/v1"):
            raise ValueError(f"unknown lexicon schema {data.get('schema')!r}")
        return cls((Entry.from_dict(d) for d in data.get("entries", [])), name=data.get("name", ""))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> Lexicon:
        p = Path(path)
        if not p.exists():
            return cls(name=p.stem)
        return cls.from_json(json.loads(p.read_text(encoding="utf-8")))

    # -- layering
    @classmethod
    def merged(cls, layers: Iterable[Lexicon | None], *, name: str = "merged") -> Lexicon:
        """One view over layers in order (e.g. persona, user, session). Later layers override scalar fields;
        readings, variants and aliases are unioned (alias counts summed, max confidence); counts summed.
        The layers are not modified."""
        out = cls(name=name)
        for layer in layers:
            if layer is None:
                continue
            for e in layer:
                cur = out._e.get(e.key)
                if cur is None:
                    out._e[e.key] = Entry.from_dict(e.to_dict())
                    continue
                for lang, rs in e.readings.items():
                    dst = cur.readings.setdefault(lang, [])
                    dst.extend(r for r in rs if r not in dst)
                cur.variants.extend(v for v in e.variants if v not in cur.variants)
                for a in e.aliases:
                    ex = cur.find_alias(a.text)
                    if ex is None:
                        cur.aliases.append(Alias(**asdict(a)))
                    else:
                        ex.count += a.count
                        ex.confidence = max(ex.confidence, a.confidence)
                        ex.last_seen = max(ex.last_seen, a.last_seen)
                cur.count += e.count
                for k in ("category", "source", "note"):
                    if getattr(e, k):
                        setattr(cur, k, getattr(e, k))
                cur.updated = max(cur.updated, e.updated)
                cur._phones = None
        out._bump()
        return out


# ------------------------------------------------------------------------------------------- from persona cards

_PAREN_READING = re.compile(r"([\u3400-\u9fff\u3005]{2,})[\uff08(]([\u3041-\u309f\u30fc\s]{2,})[)\uff09]")
_PN_OK = re.compile(r"^[\u30a0-\u30ff\u3400-\u9fff\u3005\u30fb]{2,}$")  # kanji / katakana only


def _proper_nouns(text: str) -> list[tuple[str, str]]:
    """(surface, katakana reading) for Sudachi proper nouns in a sentence; [] without Sudachi."""
    tok = R._sudachi()
    if isinstance(tok, Exception):
        return []
    from sudachipy import SplitMode  # type: ignore
    out = []
    for m in tok[0].tokenize(text, SplitMode.C):
        pos = m.part_of_speech()
        if pos[1] == "固有名詞" and _PN_OK.match(m.surface()):
            out.append((m.surface(), m.reading_form()))
    return out


def _load_card(card: dict | str | Path) -> dict:
    if isinstance(card, dict):
        return card
    import yaml  # type: ignore
    return yaml.safe_load(Path(card).read_text(encoding="utf-8")) or {}


def persona_line(card: dict | str | Path) -> str:
    """One line about the character for the judge: 「アリス（ありす）：デスクトップの音声コンパニオン…」."""
    card = _load_card(card)
    ident = card.get("identity") or {}
    name = ident.get("name") or (card.get("meta") or {}).get("id") or ""
    rd = ident.get("reading")
    head = f"{name}（{rd}）" if rd and rd != name else name
    summ = str(ident.get("summary") or "").strip()
    return f"{head}：{summ}" if summ else head


def _add_name(lex: Lexicon, name: str, rd: str | None, lang: str, source: str, note: str = "") -> None:
    """Relations often give the reading of the given name only (佐藤健太 / けんた). If the reading is clearly
    shorter than the name, attach it to the trailing two kanji and add the full name without a reading."""
    han = [c for c in name if R.char_script(c) == "han"]
    if rd and len(han) >= 3 and len(rd) < len(name) + 1 and len(han) == len(name):
        lex.add(name[-2:], lang=lang, reading=rd, category="person", source=source, note=note)
        lex.add(name, lang=lang, category="person", source=source, note=note)
    else:
        lex.add(name, lang=lang, reading=rd, category="person", source=source, note=note)


def from_persona(card: dict | str | Path, *, scan_text: bool = True, source: str = "persona") -> Lexicon:
    """Build a lexicon from a persona card (persona-spec/v1 dict or YAML path).

    Collected: identity.name (+ reading, aliases as variants), relations[].name (+ reading), likes / dislikes
    items, words written as 「漢字（よみ）」 anywhere in the card (the reading is taken), and - with
    `scan_text` - Sudachi proper nouns found in identity.summary, facts and background lines."""
    if not isinstance(card, dict):
        import yaml  # type: ignore
        card = yaml.safe_load(Path(card).read_text(encoding="utf-8"))
    meta = card.get("meta") or {}
    lang = meta.get("language", "ja")
    lex = Lexicon(name=f"persona:{meta.get('id', '')}")
    ident = card.get("identity") or {}
    if ident.get("name"):
        e = lex.add(ident["name"], lang=lang, reading=ident.get("reading"), category="persona_name", source=source,
                    note="キャラクター自身の名前")
        for a in ident.get("aliases") or []:
            if norm_key(a) != e.key and a not in e.variants:
                e.variants.append(a)
        e.touch()
    for rel in card.get("relations") or []:
        if isinstance(rel, dict) and rel.get("name"):
            _add_name(lex, rel["name"], rel.get("reading"), lang, source,
                      note=("キャラクターの身近な人：" + str(rel.get("who") or "").split("。")[0]).rstrip("："))

    texts: list[str] = []

    def walk(x):
        if isinstance(x, str):
            texts.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(card)
    for t in texts:
        for surf, rd in _PAREN_READING.findall(t):
            lex.add(surf, lang=lang, reading=rd.replace(" ", ""), category="term", source=source,
                    note="キャラクターの設定に出てくる言葉")
    if scan_text:
        scan = [ident.get("summary") or ""]
        scan += [f.get("text", "") for f in ident.get("facts") or [] if isinstance(f, dict)]
        for b in card.get("background") or []:
            scan.append(b.get("text", "") if isinstance(b, dict) else str(b))
        for rel in card.get("relations") or []:
            if isinstance(rel, dict):
                scan.append(rel.get("who", ""))
        for t in scan:
            for surf, rd in _proper_nouns(t):
                if surf not in lex:
                    lex.add(surf, lang=lang, category="proper_noun", source=source,
                            note="キャラクターの設定に出てくる固有名詞")
    return lex
