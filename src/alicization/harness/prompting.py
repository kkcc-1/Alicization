"""System prompt and reminder for every reply model, rendered from the character spec (opt-in).

When the pipeline config names a spec (``persona_spec: configs/personas/alice.yaml``) the controller asks this
provider instead of using ``persona`` / ``personas`` text. Without a spec the controller keeps today's prompt.

Layout of ``system_prompt`` (stable parts first so server-side prefix caches keep hitting):

  1. character card for the reply language            fixed per (spec, variant, language)
  2. harness rules (tools, notifications), optional   fixed per session
  3. language rule (+ input note)                      fixed per session; same text as core/controller.py
  4. memory block from MemoryStore.preload, optional   fixed per session (per user)
  5. clock line                                        changes every minute: always last

``reminder`` goes right before the user turn (worker field ``reminder``): the spec's reminder for the reply
language (+ how to address the user) and the per-turn retrieved memories (``MemoryBlock.retrieved``), which
change every turn and therefore stay out of the system prompt.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from alicization.brain.persona import (DEFAULT_BOUNDARY_REMINDERS, MemoryBlock, PersonaSpec, boundary_reminders,
                                        guard_boundary_reminders, identity_lines, identity_reminder, load_spec,
                                        render_memory, render_reminder, render_retrieved, render_system_prompt,
                                        validate_spec)
from alicization.turn.language import INPUT_NOTES, LANGUAGE_RULES, REMINDERS, REPLY_LANGUAGES

log = logging.getLogger("prompting")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WEEKDAYS = {"ja": "月火水木金土日", "zh": "一二三四五六日"}


def time_line(now: datetime, lang: str, spoken: bool = False) -> str:
    """Same sentence as ``core.controller.time_line`` (kept in sync by internal regression checks)."""
    if lang == "zh":
        return (f"当前日期时间：{now.year}年{now.month}月{now.day}日 星期{WEEKDAYS['zh'][now.weekday()]} "
                f"{now:%H:%M}（{now.tzname()}）。被问到时间或日期时用它回答。")
    if lang == "en":
        return f"Current date and time: {now:%A, %B} {now.day}, {now:%Y, %H:%M} ({now.tzname()}). Use it if asked about the time or date."
    head = f"現在の日時：{now.year}年{now.month}月{now.day}日（{WEEKDAYS['ja'][now.weekday()]}）{now:%H:%M}（{now.tzname()}）。"
    if not spoken:
        return head + "時間や日付を聞かれたらこれを使ってください。"
    # The spoken form in kanji numerals: replies are spoken and Qwen3.8 mis-converts the digits itself
    # (「一一日の十二日」). Per brain (brains.items[].spoken_time), internal architecture.
    from alicization.core.spoken_time import spoken_line_ja
    return head + spoken_line_ja(now)


def _bounded(text: str, max_chars: int) -> str:
    """Cut at a line boundary so a long block never pushes the clock line out or grows without limit."""
    if len(text) <= max_chars:
        return text
    out, used = [], 0
    for line in text.split("\n"):
        if used + len(line) + 1 > max_chars:
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


@dataclass
class PersonaPromptProvider:
    spec_path: str
    variant: str = "card"                  # card | long | minimal (brain.persona.VARIANTS)
    example_format: str = "arrow"
    input_language: str = "auto"           # for the optional input note (turn.language.INPUT_NOTES)
    input_notes: dict[str, str] = field(default_factory=dict)
    max_rules_chars: int = 1500
    max_memory_chars: int = 2000
    max_retrieved_chars: int = 700
    localized_card: bool = False           # v2: render localized.<lang> core sections when reply language != card language
    spec: PersonaSpec | None = None
    _cards: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.spec is None:
            path = self.spec_path
            if not os.path.isabs(path) and not os.path.exists(path):
                path = os.path.join(REPO, path)          # configs/personas/... relative to the repository
            self.spec = load_spec(path)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | str | None) -> "PersonaPromptProvider | None":
        """``None`` / ``{}`` -> None (the controller keeps its own prompt). A string is the spec path."""
        if not cfg:
            return None
        if isinstance(cfg, str):
            return cls(cfg)
        cfg = dict(cfg)
        path = cfg.pop("spec", None) or cfg.pop("spec_path", None)
        if not path:
            return None
        return cls(path, **cfg)

    def card(self, language: str, profile: str = "full") -> str:
        """The character card for ``language``. ``profile: compact`` (an audio brain's persona_profile,
        internal architecture) renders the ``compact`` variant instead of ``self.variant``."""
        lang = language if language in REPLY_LANGUAGES else "ja"
        if profile == "compact":
            key = f"{lang}:compact"
            if key not in self._cards:
                self._cards[key] = render_system_prompt(self.spec, "compact", None, self.example_format,
                                                        language=lang, localized_card=self.localized_card)
            return self._cards[key]
        if lang not in self._cards:
            self._cards[lang] = render_system_prompt(self.spec, self.variant, None, self.example_format,
                                                     language=lang, localized_card=self.localized_card)
        return self._cards[lang]

    def identity_lines(self, language: str) -> list[str]:
        """The card's self-introduction line(s) for ``language`` (``catchphrases[].identity``)."""
        return identity_lines(self.spec, language if language in REPLY_LANGUAGES else "ja")

    def identity_reminder(self, language: str) -> str | None:
        return identity_reminder(self.spec, language if language in REPLY_LANGUAGES else "ja")

    def boundary_reminders(self, language: str) -> dict[str, str]:
        return boundary_reminders(self.spec, language if language in REPLY_LANGUAGES else "ja")

    def guard_boundary_reminders(self, language: str) -> dict[str, str]:
        return guard_boundary_reminders(self.spec, language if language in REPLY_LANGUAGES else "ja")

    def entity_terms(self) -> list[str]:
        return self.spec.entity_terms() if self.spec is not None else []

    def system_prompt(self, language: str, now: datetime | None, *, memory: MemoryBlock | None = None,
                      harness_rules: str | None = None, input_language: str | None = None,
                      spoken_time: bool = False) -> str:
        lang = language if language in REPLY_LANGUAGES else "ja"
        parts = [self.card(lang)]
        if harness_rules and harness_rules.strip():
            parts.append(_bounded(harness_rules.strip(), self.max_rules_chars))
        if lang in LANGUAGE_RULES:
            parts.append(LANGUAGE_RULES[lang])
        key = f"{lang}<-{input_language or self.input_language}"
        note = self.input_notes.get(key, INPUT_NOTES.get(key))
        if note:
            parts.append(note)
        if memory is not None:
            parts.append(_bounded(render_memory(memory, lang, data_note=True), self.max_memory_chars))
        if now is not None:
            parts.append(time_line(now, lang, spoken=spoken_time))
        return "\n".join(parts)

    def unclear_reply(self, language: str) -> str | None:
        """The card's "please say it again" line (``unclear_reply``) for ``language``, None when it has none."""
        return self.spec.unclear_reply(language if language in REPLY_LANGUAGES else "ja")

    @property
    def character_name(self) -> str | None:
        """The card's ``identity.name`` (how the memory labels what the character said), None when it has none."""
        try:
            return str(self.spec.name).strip() or None
        except (KeyError, TypeError, AttributeError):
            return None

    def stop_reply(self, language: str) -> str | None:
        """The card's short answer to a bare "stop" (``stop_reply``) for ``language``, None when it has none."""
        return self.spec.stop_reply(language if language in REPLY_LANGUAGES else "ja")

    def lang_switch_reply(self, language: str) -> str | None:
        """The card's line for a request to reply in ``language`` (``lang_switch_reply``), None when it has none."""
        return self.spec.lang_switch_reply(language if language in REPLY_LANGUAGES else "ja")

    def lang_switched_reply(self, language: str) -> str | None:
        """The card's confirmation after switching the replies to ``language`` (``lang_switched_reply``)."""
        return self.spec.lang_switched_reply(language if language in REPLY_LANGUAGES else "ja")

    def think_reply(self, language: str) -> str | None:
        """The card's line while the think tool works (``think_reply``) for ``language``, None when it has none."""
        return self.spec.think_reply(language if language in REPLY_LANGUAGES else "ja")

    def denied_reply(self, language: str) -> str | None:
        """The card's line for declined desktop tool calls (``denied_reply``) for ``language``, None when it has
        none."""
        return self.spec.denied_reply(language if language in REPLY_LANGUAGES else "ja")

    def reminder(self, language: str, *, memory: MemoryBlock | None = None, profile: str = "full") -> str:
        lang = language if language in REPLY_LANGUAGES else "ja"
        rem = (render_reminder(self.spec, memory, language=lang) if profile == "full" else
               render_reminder(self.spec, memory, language=lang, profile=profile))
        retrieved = render_retrieved(memory, lang) if memory is not None else ""
        if retrieved:
            rem = _bounded(retrieved, self.max_retrieved_chars) + "\n" + rem
        return rem


def now_in(tz: str) -> datetime:
    return datetime.now(ZoneInfo(tz))


# ------------------------------------------------------------------ harness core adapter
_CLOCK_PREFIXES = ("現在の日時：", "当前日期时间：", "Current date and time:")


def split_controller_base(base: str, lang: str) -> tuple[str, list[str]]:
    """Split the controller's prompt (``core.controller.DuplexController.system_prompt``: config persona, then
    the language rule, the optional input note and the clock line) into (persona, controller lines).

    The controller lines start at the LAST line equal to ``LANGUAGE_RULES[lang]``; without one (unknown
    language), at the clock line; without either, there are none."""
    lines = base.split("\n") if base else []
    rule = LANGUAGE_RULES.get(lang)
    cut = None
    if rule is not None:
        idx = [i for i, ln in enumerate(lines) if ln == rule]
        cut = idx[-1] if idx else None
    if cut is None:
        idx = [i for i, ln in enumerate(lines) if ln.startswith(_CLOCK_PREFIXES)]
        cut = idx[-1] if idx else None
    if cut is None:
        return base, []
    return "\n".join(lines[:cut]), lines[cut:]


@dataclass
class HarnessPromptProvider:
    """What the harness core calls (``controller.harness.prompt_provider.factory``): ``system_prompt(persona, lang)``
    for the persona part of the system prompt and ``reminder(lang, memory)`` for the per-turn reminder.

    The core (``HarnessRuntime.compose_system_prompt``) passes the configured persona only and lays out the rest
    itself: language rule, harness rules, preloaded memory, clock line last. ``mode: replace`` (default): the
    character card for ``lang`` replaces the persona. ``mode: wrap``: the card, then the persona (kept as extra
    instructions). A full controller prompt (persona + language rule + clock line, the pre-W7 call) still works:
    the controller lines after the persona are kept once, in order. Memory is never rendered here."""
    provider: PersonaPromptProvider
    mode: str = "replace"
    # accepts ``profile=`` in system_prompt / reminder (an audio brain's persona_profile: compact); the harness core
    # only passes it to providers that say so (a custom card has no compact form)
    supports_profiles = True

    def system_prompt(self, base: str, lang: str, profile: str = "full") -> str:
        card = self.provider.card(lang) if profile == "full" else self.provider.card(lang, profile)
        if self.mode == "wrap":
            return "\n".join(x for x in (card, base) if x)
        _persona, tail = split_controller_base(base or "", lang)
        return "\n".join([card, *tail])

    def __call__(self, base: str, lang: str) -> str:
        return self.system_prompt(base, lang)

    def reminder(self, lang: str, memory: MemoryBlock | None = None, profile: str = "full") -> str:
        """The spec's reminder for ``lang``, after the per-turn retrieved memories (``memory.retrieved``) if any;
        called by the core for every request (``HarnessRuntime.reminder``)."""
        if profile != "full":
            return self.provider.reminder(lang, memory=memory, profile=profile)
        return self.provider.reminder(lang, memory=memory)

    def identity_lines(self, lang: str) -> list[str]:
        return self.provider.identity_lines(lang)

    def identity_reminder(self, lang: str) -> str | None:
        return self.provider.identity_reminder(lang)

    def boundary_reminders(self, lang: str) -> dict[str, str]:
        return self.provider.boundary_reminders(lang)

    def guard_boundary_reminders(self, lang: str) -> dict[str, str]:
        return self.provider.guard_boundary_reminders(lang)

    def entity_terms(self) -> list[str]:
        return self.provider.entity_terms()

    def unclear_reply(self, lang: str) -> str | None:
        return self.provider.unclear_reply(lang)

    @property
    def spec(self) -> PersonaSpec | None:
        return getattr(self.provider, "spec", None)

    @property
    def character_name(self) -> str | None:
        return getattr(self.provider, "character_name", None)

    def stop_reply(self, lang: str) -> str | None:
        fn = getattr(self.provider, "stop_reply", None)
        return fn(lang) if callable(fn) else None

    def lang_switch_reply(self, lang: str) -> str | None:
        fn = getattr(self.provider, "lang_switch_reply", None)
        return fn(lang) if callable(fn) else None

    def lang_switched_reply(self, lang: str) -> str | None:
        fn = getattr(self.provider, "lang_switched_reply", None)
        return fn(lang) if callable(fn) else None

    def think_reply(self, lang: str) -> str | None:
        fn = getattr(self.provider, "think_reply", None)
        return fn(lang) if callable(fn) else None

    def denied_reply(self, lang: str) -> str | None:
        fn = getattr(self.provider, "denied_reply", None)
        return fn(lang) if callable(fn) else None


def harness_prompt_provider(spec: str, mode: str = "replace", **kwargs: Any) -> HarnessPromptProvider:
    """``prompt_provider.factory: alicization.harness.prompting:harness_prompt_provider`` with
    ``kwargs: {spec: configs/personas/alice.yaml, mode: replace, variant: card}``."""
    if mode not in ("replace", "wrap"):
        raise ValueError("mode must be replace or wrap")
    return HarnessPromptProvider(PersonaPromptProvider(spec, **kwargs), mode=mode)


# ------------------------------------------------------------------ persona catalog and custom persona (desk)
# Top-level pipeline config ``personas: {default: alice, fallback: alice, dir: configs/personas}``: every
# persona-spec YAML in ``dir`` is a built-in card the client can pick (``session.update.persona_id``); a non-empty
# free-text ``session.update.persona`` is a custom card that replaces the persona section only (language rules,
# harness rules, memory and clock stay in place; internal architecture).
CATALOG_KEYS = frozenset({"default", "fallback", "dir", "user_dir", "localized_card", "custom_max_chars"})
CUSTOM_ID = "custom"
CUSTOM_MAX_CHARS = 4000
CUSTOM_MAX_CHARS_LIMIT = 200_000

# Header of a custom card per reply language; the user's text follows it verbatim (after sanitising).
CUSTOM_HEADERS = {
    "ja": ("以下はユーザーが決めたキャラクター設定です。あなたはこのキャラクターとして、声で会話します。"
           "設定に書かれた性格・話し方・呼び方・返答の長さを守ってください。"
           "声で読み上げられるので、絵文字、記号、ト書き、角括弧のタグは書かないでください。"),
    "zh": ("下面是用户设定的角色。你就是这个角色，用语音和用户对话。请遵守设定里的性格、说话方式、称呼和回答长度。"
           "回答会被朗读出来，所以不要写表情符号、符号、舞台提示或方括号标签。"),
    "en": ("Below is a character the user defined. You are this character and talk with the user by voice. Keep the "
           "personality, way of speaking, form of address and reply length it describes. Replies are read aloud: "
           "no emoji, symbols, stage directions or bracket tags."),
}
CUSTOM_REMINDERS = {
    "ja": "あなたは上の設定のキャラクター{name}。その性格と話し方を崩さず、話し言葉で答える。",
    "zh": "你是上面设定的角色{name}。保持这个性格和说话方式，用口语回答。",
    "en": "You are the character defined above{name}. Keep that personality and way of speaking; answer in spoken style.",
}
_NAME_LINE = re.compile(r"^\s*(?:名前|なまえ|名字|名称|姓名|角色名|角色名称|角色|人物名|Name|name)\s*[:：]\s*(.+?)\s*$", re.M)
_NAME_INLINE = re.compile(r"(?:你是|你叫|あなたは)\s*[「『\"']([^「」『』\"'\n]{1,24})[」』\"']")
# control characters except tab / newline, zero-width and bidi controls, BOM
_BAD_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f​-‏‪-‮⁠-⁤﻿]")


def sanitize_persona_text(text: str | None, max_chars: int = CUSTOM_MAX_CHARS) -> str:
    """Free text from the page -> a bounded, printable block: CR/LF normalised, control / zero-width / bidi
    characters dropped, runs of blank lines collapsed, trailing spaces trimmed, cut to ``max_chars``."""
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = _BAD_CHARS.sub("", t)
    lines = [ln.rstrip() for ln in t.split("\n")]
    out: list[str] = []
    for ln in lines:
        if not ln and out and not out[-1]:
            continue
        out.append(ln)
    t = "\n".join(out).strip()
    return t[:max_chars].rstrip()


def custom_persona_name(text: str) -> str | None:
    """The character name if the text has a 名前： / 角色名： / Name: line or explicit 你是「…」/あなたは「…」."""
    m = _NAME_LINE.search(text or "")
    if not m:
        m = _NAME_INLINE.search(text or "")
    if not m:
        return None
    name = m.group(1).strip().strip("「」『』\"'")
    return name[:32] or None


def custom_persona_id(text: str, max_chars: int = CUSTOM_MAX_CHARS) -> str:
    """Stable content-hashed persona id for a custom card so switching between two custom personas isolates
    them cleanly in ECP history and persona-scoped memory."""
    norm = sanitize_persona_text(text, max_chars)
    if not norm:
        return CUSTOM_ID
    return f"{CUSTOM_ID}-{hashlib.sha1(norm.encode('utf-8')).hexdigest()[:8]}"


@dataclass
class CustomPersonaProvider:
    """A user-written persona (``session.update.persona``): same interface as ``HarnessPromptProvider``
    (``system_prompt(base, lang)`` renders the persona section, ``reminder(lang, memory)`` the per-turn reminder)."""
    text: str
    max_retrieved_chars: int = 700
    max_chars: int = CUSTOM_MAX_CHARS

    def __post_init__(self) -> None:
        self.text = sanitize_persona_text(self.text, self.max_chars)
        self.name = custom_persona_name(self.text)
        self.persona_id = custom_persona_id(self.text, self.max_chars)

    @property
    def character_name(self) -> str | None:
        """The 名前 / Name line only (the memory's label for what the character said); None without one, so the
        memory falls back to its configured name instead of a first line that may not be a name."""
        return self.name

    @property
    def label(self) -> str:
        """The 名前 / Name line, else the first line of the text (at most 24 characters), else カスタム."""
        if self.name:
            return self.name
        first = next((ln.strip() for ln in self.text.split("\n") if ln.strip()), "")
        return first[:24] or "カスタム"

    def card(self, lang: str) -> str:
        lang = lang if lang in CUSTOM_HEADERS else "ja"
        return CUSTOM_HEADERS[lang] + "\n" + self.text

    def system_prompt(self, base: str, lang: str) -> str:
        _persona, tail = split_controller_base(base or "", lang)
        return "\n".join([self.card(lang), *tail])

    def __call__(self, base: str, lang: str) -> str:
        return self.system_prompt(base, lang)

    def entity_terms(self) -> list[str]:
        return [self.name] if self.name and len(self.name) >= 2 else []

    def guard_boundary_reminders(self, lang: str) -> dict[str, str]:
        return guard_boundary_reminders(None, lang, name=self.name)

    def identity_reminder(self, lang: str) -> str | None:
        if not self.name:
            return None
        if lang == "zh":
            return f"（用户在问你是谁。请以「{self.name}」的身份自然自我介绍。）"
        if lang == "en":
            return f"(The user is asking who you are. Introduce yourself naturally as {self.name}.)"
        return f"（ユーザーはあなたが誰かを聞いている。「{self.name}」として自然に名乗る。）"

    def reminder(self, lang: str, memory: MemoryBlock | None = None) -> str:
        lang = lang if lang in CUSTOM_REMINDERS else "ja"
        if self.name:
            name = f" ({self.name})" if lang == "en" else f"「{self.name}」"
        else:
            name = ""
        rem = CUSTOM_REMINDERS[lang].format(name=name)
        if memory is not None and memory.address:
            rem += (f" Call the user \"{memory.address}\"." if lang == "en"
                    else f"称呼对方为「{memory.address}」。" if lang == "zh" else f"相手のことは「{memory.address}」と呼ぶ。")
        rem += REMINDERS.get(lang, "")
        retrieved = render_retrieved(memory, lang) if memory is not None else ""
        if retrieved:
            rem = _bounded(retrieved, self.max_retrieved_chars) + "\n" + rem
        return rem


# Owner-edited cards (internal architecture): with ``user_dir`` the catalog also reads ``<user_dir>/<id>.yaml``
# (a card with a built-in id overrides it) and ``<user_dir>/_settings.json`` ({"default": "<id>"}, the owner's
# default persona), and the admin routes can write both. Without ``user_dir`` the catalog is read-only as before.
PERSONA_ID = re.compile(r"[a-z0-9_-]{1,32}")
RESERVED_IDS = frozenset({CUSTOM_ID, "default", "preview"})   # route words and the custom card's id
CARD_MAX_BYTES = 96 * 1024
SETTINGS_FILE = "_settings.json"


class CardError(ValueError):
    """A rejected catalog request: ``code`` (snake_case), a Chinese ``message`` for the page, the HTTP ``status``."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def check_persona_id(pid: Any) -> str:
    if not isinstance(pid, str) or not PERSONA_ID.fullmatch(pid):
        raise CardError("invalid_id", "人格 id 只能是 1–32 个小写字母、数字、- 或 _")
    return pid


def card_prompts(spec: PersonaSpec, *, localized_card: bool = False) -> dict[str, str]:
    """The persona section this card renders for a Japanese and a Chinese reply (what the model gets as the
    character card: no harness rules, language rule, memory or clock)."""
    p = PersonaPromptProvider(spec.path or "", spec=spec, localized_card=localized_card)
    return {"ja": p.card("ja"), "zh": p.card("zh")}


def parse_card(text: Any, pid: str | None = None) -> PersonaSpec:
    """Card text from the page -> a validated, renderable spec, or ``CardError`` naming the problem."""
    if not isinstance(text, str):
        raise CardError("invalid_card", "yaml 字段必须是字符串")
    if len(text.encode("utf-8")) > CARD_MAX_BYTES:
        raise CardError("card_too_large", f"人格卡超过 {CARD_MAX_BYTES // 1024} KB", 413)
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f"第 {mark.line + 1} 行第 {mark.column + 1} 列" if mark is not None else "位置不明"
        problem = getattr(e, "problem", None) or str(e)
        raise CardError("invalid_card", f"YAML 语法错误（{where}）：{problem}") from None
    if not isinstance(raw, dict):
        raise CardError("invalid_card", "人格卡必须是 YAML 映射（键: 值 的形式）")
    try:
        validate_spec(raw)
        spec = PersonaSpec(raw=raw)
        own_id = spec.id
    except Exception as e:  # noqa: BLE001 - validate_spec raises ValueError; odd shapes raise others
        raise CardError("invalid_card", f"人格卡校验失败：{e}") from None
    if own_id and not isinstance(own_id, str):
        raise CardError("invalid_card", "meta.id 必须是字符串")
    if pid is not None and own_id and own_id != pid:
        raise CardError("id_mismatch", f"卡片里的 meta.id（{own_id}）与要保存的 id（{pid}）不一致")
    try:
        card_prompts(spec)
    except Exception as e:  # noqa: BLE001 - a card that validates but cannot render must not be saved
        raise CardError("invalid_card", f"人格卡无法渲染：{type(e).__name__}: {e}") from None
    return spec


def atomic_write(path: str, data: bytes, mode: int = 0o600) -> None:
    """Temp file in the same directory + fsync + rename: readers see the old or the new file, never a part."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@dataclass
class PersonaCatalog:
    """The persona cards of a server: the built-in ones (one per persona-spec YAML in ``dir``, read once) and, with
    ``user_dir``, the owner's cards and overrides (written by the admin routes). Providers are cached per card
    (their rendered cards too), so sessions share them; a save or delete drops that card's provider.

    Readers (sessions on the event loop) and writers (admin routes in worker threads) may run at once: writers
    hold ``_lock`` and publish new dicts instead of mutating the ones readers may be iterating."""
    dir: str
    config_default: str
    entries: dict[str, PersonaSpec] = field(default_factory=dict)
    fallback: str | None = None
    user_dir: str | None = None
    localized_card: bool = False
    builtin: dict[str, PersonaSpec] = field(default_factory=dict)
    user: dict[str, PersonaSpec] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    owner_default: str | None = None
    custom_max_chars: int = CUSTOM_MAX_CHARS
    _providers: dict[str, HarnessPromptProvider] = field(default_factory=dict, repr=False)
    _lock: Any = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        if not self.builtin:
            self.builtin = dict(self.entries)
        self._rebuild()

    @staticmethod
    def split_config(section: Any) -> tuple[dict[str, Any] | None, dict[str, str]]:
        """Top-level ``personas`` -> (catalog keys or None, per-language persona texts). ``personas`` used to be
        only ``{ja|zh|en: text}`` (baseline.yaml); the catalog form is recognised by its ``dir`` key, and the two
        can coexist after ``extends`` merges a catalog over a language map."""
        d = dict(section or {})
        if "dir" not in d:
            return None, {k: v for k, v in d.items() if isinstance(v, str)}
        cat = {k: d[k] for k in CATALOG_KEYS if k in d}
        rest = {k: v for k, v in d.items() if k not in CATALOG_KEYS and isinstance(v, str)}
        return cat, rest

    @classmethod
    def from_config(cls, section: Any) -> "PersonaCatalog | None":
        cat, _ = cls.split_config(section)
        if cat is None:
            return None
        path = str(cat["dir"])
        if not os.path.isabs(path) and not os.path.isdir(path):
            path = os.path.join(REPO, path)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"personas.dir {path} is not a directory")
        entries: dict[str, PersonaSpec] = {}
        # Pass 1: flat *.yaml / *.yml cards first (preserves strict precedence for frozen built-in cards).
        for fn in sorted(os.listdir(path)):
            if not fn.endswith((".yaml", ".yml")):
                continue
            try:
                spec = load_spec(os.path.join(path, fn))
            except Exception as e:  # noqa: BLE001 - one broken card must not take the server down
                log.warning("persona card %s skipped: %s", fn, e)
                continue
            pid = spec.id or os.path.splitext(fn)[0]
            if pid in entries:
                log.warning("persona id %s defined twice; keeping %s", pid, entries[pid].path)
                continue
            entries[pid] = spec
        # Pass 2: directory-based personas (<dir>/<id>/persona.yaml + optional SOUL.md).
        root_real = os.path.realpath(os.path.abspath(path))
        for fn in sorted(os.listdir(path)):
            sub = os.path.join(path, fn)
            if not os.path.isdir(sub):
                continue
            try:
                if os.path.commonpath([os.path.realpath(sub), root_real]) != root_real:
                    log.warning("persona directory %s skipped: symlink escapes personas.dir", fn)
                    continue
            except ValueError:
                log.warning("persona directory %s skipped: symlink escapes personas.dir", fn)
                continue
            if not any(os.path.isfile(os.path.join(sub, y)) for y in ("persona.yaml", "persona.yml")):
                continue
            try:
                spec = load_spec(sub)
            except Exception as e:  # noqa: BLE001
                log.warning("persona directory %s skipped: %s", fn, e)
                continue
            pid = spec.id or fn
            if pid in entries:
                log.warning("persona id %s defined twice; keeping %s", pid, entries[pid].path)
                continue
            entries[pid] = spec
        if not entries:
            raise ValueError(f"no persona cards in {path}")
        default = None
        for cand in (cat.get("default"), cat.get("fallback")):
            if cand and cand in entries:
                default = cand
                break
            if cand:
                log.warning("persona %s not found in %s", cand, path)
        if default is None:
            if cat.get("default") or cat.get("fallback"):
                raise ValueError(f"personas.default / fallback not in {sorted(entries)}")
            default = next(iter(entries))
        user_dir = os.path.abspath(str(cat["user_dir"])) if cat.get("user_dir") else None
        cmax = cat.get("custom_max_chars", CUSTOM_MAX_CHARS)
        if isinstance(cmax, bool) or not isinstance(cmax, int) or not CUSTOM_MAX_CHARS <= cmax <= CUSTOM_MAX_CHARS_LIMIT:
            raise ValueError(f"personas.custom_max_chars must be an integer from {CUSTOM_MAX_CHARS} to "
                             f"{CUSTOM_MAX_CHARS_LIMIT}, got {cmax!r}")
        c = cls(dir=path, config_default=default, entries=entries, fallback=cat.get("fallback"), user_dir=user_dir,
                localized_card=bool(cat.get("localized_card", False)), custom_max_chars=cmax)
        if user_dir is not None:
            c._load_user()
        return c

    # ------------------------------------------------------------------ owner cards on disk
    def _user_path(self, pid: str) -> str:
        assert self.user_dir is not None and PERSONA_ID.fullmatch(pid)
        return os.path.join(self.user_dir, f"{pid}.yaml")

    def _load_user(self) -> None:
        """Read ``user_dir`` (absent = no owner cards yet). A broken card or settings file is skipped with a warning."""
        assert self.user_dir is not None
        user: dict[str, PersonaSpec] = {}
        owner_default = None
        if os.path.isdir(self.user_dir):
            for fn in sorted(os.listdir(self.user_dir)):
                pid, ext = os.path.splitext(fn)
                if ext != ".yaml":
                    continue
                if not PERSONA_ID.fullmatch(pid) or pid in RESERVED_IDS:
                    log.warning("owner persona card %s skipped: bad file name", fn)
                    continue
                path = os.path.join(self.user_dir, fn)
                try:
                    with open(path, encoding="utf-8") as f:
                        spec = parse_card(f.read(), pid)
                except Exception as e:  # noqa: BLE001
                    log.warning("owner persona card %s skipped: %s", fn, e)
                    continue
                spec.path = path
                user[pid] = spec
            sp = os.path.join(self.user_dir, SETTINGS_FILE)
            if os.path.exists(sp):
                try:
                    with open(sp, encoding="utf-8") as f:
                        owner_default = (json.load(f) or {}).get("default")
                except Exception as e:  # noqa: BLE001
                    log.warning("persona settings %s ignored: %s", sp, e)
        with self._lock:
            self.user = user
            self.owner_default = owner_default if isinstance(owner_default, str) else None
            self._rebuild()

    def _rebuild(self) -> None:
        """Publish the merged view: built-ins in file order (an override keeps the built-in's place), then the
        owner's new cards by id. New dicts, so a reader iterating the old ones is not disturbed."""
        entries = dict(self.builtin)
        sources = {pid: "builtin" for pid in self.builtin}
        for pid in sorted(self.user):
            entries[pid] = self.user[pid]
            sources[pid] = "override" if pid in self.builtin else "user"
        self.entries, self.sources = entries, sources

    def _write_settings(self) -> None:
        assert self.user_dir is not None
        os.makedirs(self.user_dir, mode=0o700, exist_ok=True)
        data = {"default": self.owner_default} if self.owner_default else {}
        atomic_write(os.path.join(self.user_dir, SETTINGS_FILE),
                     (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))

    # ------------------------------------------------------------------ reading
    @property
    def default(self) -> str:
        """The effective default persona: the owner's choice while that card exists, else the configured one."""
        entries = self.entries
        for cand in (self.owner_default, self.config_default, self.fallback):
            if cand and cand in entries:
                return cand
        return next(iter(entries))

    @property
    def writable(self) -> bool:
        return self.user_dir is not None

    def __contains__(self, pid: object) -> bool:
        return pid in self.entries

    def label(self, pid: str) -> str:
        return self.entries[pid].name

    def items(self) -> list[dict[str, str]]:
        # summary_zh: the card's one-line description for the (Chinese) page, only when the card has one
        out = []
        for pid, s in list(self.entries.items()):
            item = {"id": pid, "label": s.name, "summary": str(s.raw["identity"].get("summary") or "").strip()}
            zh = str(((s.raw.get("localized") or {}).get("zh") or {}).get("summary") or "").strip()
            if zh:
                item["summary_zh"] = zh
            out.append(item)
        return out

    def snapshot(self, current: dict[str, str] | None = None) -> dict[str, Any]:
        default, sources = self.default, self.sources
        items = [{**i, "source": sources.get(i["id"], "builtin"), "is_default": i["id"] == default}
                 for i in self.items()]
        # writable: the owner write routes exist (personas.user_dir is configured)
        return {"default": default, "current": (current or {}).get("id", default), "items": items,
                "writable": self.writable}

    def provider(self, pid: str) -> HarnessPromptProvider:
        with self._lock:
            if pid not in self.entries:
                # deleted between a session's check and this call (admin route in another thread): the default
                log.warning("persona %s is gone; using the default %s", pid, self.default)
                pid = self.default
            prov = self._providers.get(pid)
            if prov is None:
                spec = self.entries[pid]
                prov = HarnessPromptProvider(
                    PersonaPromptProvider(spec.path, spec=spec, localized_card=self.localized_card),
                    mode="replace",
)
                self._providers[pid] = prov
            return prov

    def detail(self, pid: str) -> dict[str, Any]:
        """``GET /api/personas/{id}``: the card as stored, where it comes from and what it renders (blocking: reads
        the file)."""
        check_persona_id(pid)
        spec, source = self.entries.get(pid), self.sources.get(pid)
        if spec is None:
            raise CardError("unknown_persona", f"没有 id 为 {pid} 的人格", 404)
        item = next(i for i in self.items() if i["id"] == pid) if pid in self.entries else {}
        with open(spec.path, encoding="utf-8") as f:
            text = f.read()
        out: dict[str, Any] = {"id": pid, "label": spec.name, "summary": item.get("summary", "")}
        if item.get("summary_zh"):
            out["summary_zh"] = item["summary_zh"]
        out.update({"source": source, "is_default": pid == self.default, "yaml": text})
        if source == "override":
            with open(self.builtin[pid].path, encoding="utf-8") as f:
                out["builtin_yaml"] = f.read()
        out["prompt"] = card_prompts(spec, localized_card=self.localized_card)
        return out

    # ------------------------------------------------------------------ writing (admin routes, worker threads)
    def _require_writable(self) -> None:
        if self.user_dir is None:
            raise CardError("not_configured", "这个服务器没有配置 personas.user_dir，人格卡只读", 404)

    def save(self, pid: str, text: Any) -> dict[str, Any]:
        """Create or replace the owner card ``pid`` (an override when ``pid`` is a built-in). Last write wins."""
        self._require_writable()
        check_persona_id(pid)
        if pid in RESERVED_IDS:
            raise CardError("reserved_id", f"{pid} 是保留字，不能用作人格 id")
        spec = parse_card(text, pid)
        path = self._user_path(pid)
        spec.path = path
        with self._lock:
            os.makedirs(self.user_dir, mode=0o700, exist_ok=True)   # type: ignore[arg-type]
            atomic_write(path, text.encode("utf-8"))
            self.user = {**self.user, pid: spec}
            self._rebuild()
            self._providers.pop(pid, None)
        log.info("persona card %s saved (%s)", pid, self.sources.get(pid))
        return self.detail(pid)

    def delete(self, pid: str) -> dict[str, Any]:
        """Remove the owner card / override ``pid`` (a built-in reappears). A built-in without override: 409."""
        self._require_writable()
        check_persona_id(pid)
        with self._lock:
            if pid not in self.user:
                if pid in self.builtin:
                    raise CardError("builtin_readonly", f"{pid} 是内置人格，不能删除（可以保存一份同 id 的卡来覆盖）", 409)
                raise CardError("unknown_persona", f"没有 id 为 {pid} 的人格", 404)
            with contextlib.suppress(FileNotFoundError):
                os.remove(self._user_path(pid))
            self.user = {k: v for k, v in self.user.items() if k != pid}
            self._rebuild()
            self._providers.pop(pid, None)
            if self.owner_default and self.owner_default not in self.entries:
                self.owner_default = None
                self._write_settings()
            restored = pid in self.builtin
        log.info("persona card %s deleted (%s)", pid, "built-in restored" if restored else "gone")
        return {"ok": True, "id": pid, "restored_builtin": restored, "default": self.default}

    def set_default(self, pid: Any) -> dict[str, Any]:
        """The owner's default persona (``_settings.json``): new sessions start with it."""
        self._require_writable()
        check_persona_id(pid)
        with self._lock:
            if pid not in self.entries:
                raise CardError("unknown_persona", f"没有 id 为 {pid} 的人格", 404)
            self.owner_default = pid
            self._write_settings()
        return self.snapshot()
