"""Batch-aware Long-Task Presence-Check Gate ("你在吗？→ 在 → 播报总结").

Design frozen in M2 decision:
- Disabled by default (``controller.harness.presence_check.enabled: false``): zero effect on benchmarks.
- Triggered ONLY for agent ``task_result`` batches when:
    ``user_idle_s >= idle_s`` AND (``task_elapsed_s >= min_task_s`` OR ``user_idle_s >= long_idle_s``)
  where ``user_idle_s`` is measured against ``last_verified_user_activity_at`` (NOT raw VAD ``_last_input_at``!).
- Supports multi-agent batch coalescing: tasks launched from the same ``origin_turn`` wait for sibling tasks
  to complete (up to ``batch_grace_s``) so the user is asked ONCE for the whole batch.
- Fixed short trilingual template (zero LLM call, zero payload leaked into conversation history before confirm).
- Confirmation window starts on playback ACK of the ping (or immediately if user barges into the ping).
- Deterministic trilingual reply classification:
    - AFFIRM ("在", "说吧", "はい", "yes", ...) -> direct turn takeover to announce parked results (no double reply).
    - DEFER ("先别说", "等一下", "あとで", "later", ...) -> intercepted BEFORE ``stop_phrases`` so task is never killed!
    - DISMISS ("不用了", "算了", "cancel") -> marks undelivered(user_dismissed).
    - OTHER / timeout -> parks cleanly with independent long TTL (4 hours, immune to 600s queue expiry); max 1 ping.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

ReplyIntent = Literal["affirm", "defer", "dismiss", "other"]

PRESENCE_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "idle_s": 60.0,               # silence since last verified assistant-directed user speech
    "min_task_s": 60.0,           # task wall-clock duration required alongside idle_s
    "long_idle_s": 180.0,         # always ask presence after this much silence regardless of task duration
    "confirm_window_s": 20.0,     # seconds after ping playback ACK to interpret user's reply as confirmation
    "max_pings": 1,               # anti-nagging hard cap per batch (never re-ping in a loop)
    "batch_grace_s": 120.0,       # max wait after first task in a batch completes for sibling tasks
    "ttl_s": 14400.0,             # 4 hours independent retention for parked/deferred agent results
}

# Fixed spoken templates (short, natural, zero payload content).
PING_SINGLE: dict[str, str] = {
    "zh": "你在吗？刚才的后台任务做完了，现在要听结果吗？",
    "ja": "いらっしゃいますか？先ほどの作業が終わりました。今お伝えしてもよろしいですか？",
    "en": "Are you there? Your background task finished. Would you like the summary now?",
}
PING_BATCH: dict[str, str] = {
    "zh": "你在吗？刚才那几个后台任务都做完了，现在要听总结吗？",
    "ja": "いらっしゃいますか？先ほどの作業がすべて終わりました。今まとめてお伝えしてもよろしいですか？",
    "en": "Are you there? All your background tasks are done. Would you like the summary now?",
}
DEFER_ACK: dict[str, str] = {
    "zh": "好的，结果我先帮你留着，你想听的时候叫我。",
    "ja": "かしこまりました、結果は残しておきますね。お聞きになりたいときに声をかけてください。",
    "en": "Okay, I'll hold the results for you. Just let me know when you're ready.",
}
DISMISS_ACK: dict[str, str] = {
    "zh": "好的，那我就不播报了。",
    "ja": "かしこまりました、お伝えするのはやめておきますね。",
    "en": "Okay, I won't read it out.",
}

# Negative guards: sentences that contain "在" / "yes" but are NOT presence confirmations.
_FALSE_AFFIRM_RE = re.compile(
    r"(在开会|在忙|在开车|在外面|在打电话|你在吗|你还在吗|不在|没空|忙着|ちょっと忙しい|会議中|busy|meeting|driving|not now)",
    re.IGNORECASE,
)
_DEFER_RE = re.compile(
    r"^(?:嗯|呃|啊|哦|那个|いや|あの|うーん|well|um|uh)?[\s，,。！!、]*"
    r"(?:等一下|等一会|等会儿|等会|稍等|先别说|先等等|待会儿|待会|一会儿再说|回头再说|过会儿再说|先放着|先留着|"
    r"ちょっと待って|あとで|後で|今じゃない|今はいい|また後で|"
    r"(?:later|wait|hold on|not now|give me a (?:sec|second|minute)|one sec)\b)",
    re.IGNORECASE,
)
_DISMISS_RE = re.compile(
    r"^(?:嗯|哦|那个|いや)?[\s，,。！!、]*"
    r"(?:不用了|算了|别说了|不要说了|不用报了|不用讲了|いらない|大丈夫です|もういい|やめといて|"
    r"(?:never\s*mind|no thanks|skip it|don't bother|dismiss|cancel)\b)",
    re.IGNORECASE,
)
_AFFIRM_RE = re.compile(
    r"^(?:嗯|呃|啊|哦|哎|诶|嘿|はい|うん|ああ|ええ|yes|yeah|yep|yup|sure|ok|okay|hey|yo)?[\s，,。！!、]*"
    r"(?:在(?:的|呢|呀|啊|这|这里)?|我在(?:的|呢)?|还在|在听|听着呢|说吧|讲吧|播吧|直接说(?:吧)?|开始说(?:吧)?|可以(?:说|讲)?|好(?:的|啊|吧)?|"
    r"はい|うん|いる(?:よ|よ)?|聞いてる|どうぞ|お願い(?:します)?|話して|教えて|いいよ|大丈夫|"
    r"yes|yeah|yep|i'?m here|here|go ahead|tell me|sure|please|ok|okay|read it|summary please)"
    r"[\s，,。！!？?、]*(?:说吧|讲吧|播吧|直接说|开始说|どうぞ|お願い|go ahead|tell me)?[\s，,。！!？?、]*$",
    re.IGNORECASE,
)


def presence_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    d = dict(raw or {})
    unknown = sorted(set(d) - set(PRESENCE_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.presence_check keys: {unknown}")
    c = {**PRESENCE_DEFAULTS, **d}
    c["enabled"] = bool(c["enabled"])
    for k in ("idle_s", "min_task_s", "long_idle_s", "confirm_window_s", "batch_grace_s", "ttl_s"):
        v = float(c[k])
        if v < 0:
            raise ValueError(f"presence_check.{k} must be >= 0")
        c[k] = v
    c["max_pings"] = max(0, int(c["max_pings"]))
    return c


def classify_presence_reply(text: str) -> ReplyIntent:
    """Deterministic trilingual classifier for user speech inside the presence confirmation window."""
    s = (text or "").strip()
    if not s or len(s) > 80:
        return "other"
    if _DEFER_RE.search(s):
        return "defer"
    if _DISMISS_RE.search(s):
        return "dismiss"
    if _FALSE_AFFIRM_RE.search(s):
        return "defer"
    if _AFFIRM_RE.match(s):
        return "affirm"
    return "other"


def ping_template(lang: str, count: int) -> str:
    k = lang if lang in PING_SINGLE else "zh"
    return PING_BATCH[k] if count > 1 else PING_SINGLE[k]


def defer_template(lang: str) -> str:
    return DEFER_ACK.get(lang, DEFER_ACK["zh"])


def dismiss_template(lang: str) -> str:
    return DISMISS_ACK.get(lang, DISMISS_ACK["zh"])


@dataclass
class PresenceBatch:
    batch_id: str
    notification_ids: list[str] = field(default_factory=list)
    state: Literal["collecting", "awaiting_presence", "ping_speaking", "presence_pinged", "deferred", "parked", "released"] = "collecting"
    first_completed_at: float = 0.0
    max_task_elapsed_s: float = 0.0
    pings_sent: int = 0
    window_until: float | None = None
    ping_response_id: str | None = None
    created_at: float = 0.0


class PresenceGate:
    """Tracks verified user activity and manages presence-gated long-task batches."""

    def __init__(self, cfg: dict[str, Any], *, clock: Any):
        self.cfg = presence_config(cfg)
        self.enabled: bool = self.cfg["enabled"]
        self._clock = clock
        self.last_verified_user_activity_at: float = clock()
        self._batches: dict[str, PresenceBatch] = {}
        self._active_ping_batch: str | None = None

    def mark_user_active(self, at: float | None = None) -> None:
        """Call ONLY on verified assistant-directed user speech or explicit UI interaction."""
        self.last_verified_user_activity_at = self._clock() if at is None else at

    def user_idle_s(self, now: float | None = None) -> float:
        t = self._clock() if now is None else now
        return max(0.0, t - self.last_verified_user_activity_at)

    def should_gate(self, task_elapsed_s: float, now: float | None = None) -> bool:
        if not self.enabled:
            return False
        idle = self.user_idle_s(now)
        if idle < self.cfg["idle_s"]:
            return False
        return task_elapsed_s >= self.cfg["min_task_s"] or idle >= self.cfg["long_idle_s"]

    def register_completion(
        self,
        notification_id: str,
        batch_id: str,
        task_elapsed_s: float,
        siblings_remaining: int,
) -> PresenceBatch:
        now = self._clock()
        b = self._batches.get(batch_id)
        if b is None or b.state == "released":
            b = PresenceBatch(
                batch_id=batch_id,
                first_completed_at=now,
                max_task_elapsed_s=task_elapsed_s,
                created_at=now,
)
            self._batches[batch_id] = b
        if notification_id not in b.notification_ids:
            b.notification_ids.append(notification_id)
        b.max_task_elapsed_s = max(b.max_task_elapsed_s, task_elapsed_s)
        if siblings_remaining > 0 and b.state == "collecting":
            return b
        # Batch is ready to decide direct vs presence gate
        if b.state in ("collecting", "parked"):
            if self.should_gate(b.max_task_elapsed_s, now):
                b.state = "awaiting_presence"
            else:
                b.state = "released"
        return b

    def check_timeouts(self, active_siblings_fn: Any) -> list[tuple[str, list[str]]]:
        """Advance batch grace timers & presence confirmation window timeouts.

        Returns list of ``(action, notification_ids)`` where action is ``'release'`` or ``'park'``.
        """
        if not self.enabled:
            return []
        now = self._clock()
        actions: list[tuple[str, list[str]]] = []
        for b in list(self._batches.values()):
            if b.state == "collecting":
                sibs = active_siblings_fn(b.batch_id)
                if sibs == 0 or (now - b.first_completed_at) >= self.cfg["batch_grace_s"]:
                    if self.should_gate(b.max_task_elapsed_s, now):
                        b.state = "awaiting_presence"
                    else:
                        b.state = "released"
                        actions.append(("release", list(b.notification_ids)))
            elif b.state == "presence_pinged" and b.window_until is not None and now >= b.window_until:
                b.state = "parked"
                b.window_until = None
                if self._active_ping_batch == b.batch_id:
                    self._active_ping_batch = None
                actions.append(("park", list(b.notification_ids)))
        return actions

    def next_ping_batch(self) -> PresenceBatch | None:
        """Return one batch ready to send its fixed-template 'are you there?' ping."""
        if not self.enabled or self._active_ping_batch is not None:
            return None
        for b in self._batches.values():
            if b.state == "awaiting_presence" and b.pings_sent < self.cfg["max_pings"] and b.notification_ids:
                return b
        return None

    def mark_ping_started(self, batch_id: str, response_id: str) -> None:
        b = self._batches.get(batch_id)
        if b is None:
            return
        b.state = "ping_speaking"
        b.ping_response_id = response_id
        self._active_ping_batch = batch_id

    def mark_ping_settled(self, batch_id: str, *, heard: bool, response_id: str | None = None) -> None:
        b = self._batches.get(batch_id)
        if b is None or b.state != "ping_speaking":
            return
        if response_id and b.ping_response_id and b.ping_response_id != response_id:
            return
        b.ping_response_id = None
        if heard:
            b.pings_sent += 1
            b.state = "presence_pinged"
            b.window_until = self._clock() + self.cfg["confirm_window_s"]
        else:
            # Cancelled before a single audio frame played -> user started talking! Arm window immediately.
            b.state = "presence_pinged"
            b.window_until = self._clock() + self.cfg["confirm_window_s"]

    def active_ping_batch(self) -> PresenceBatch | None:
        if not self.enabled or self._active_ping_batch is None:
            return None
        b = self._batches.get(self._active_ping_batch)
        if b is None or b.state not in ("ping_speaking", "presence_pinged"):
            self._active_ping_batch = None
            return None
        return b

    def handle_user_reply(self, text: str) -> tuple[ReplyIntent, list[str]] | None:
        """Evaluate user speech when a presence ping is active.

        Returns ``(intent, notification_ids)`` or ``None`` if no presence ping is active.
        """
        b = self.active_ping_batch()
        if b is None:
            return None
        now = self._clock()
        if b.state == "presence_pinged" and b.window_until is not None and now > b.window_until:
            b.state = "parked"
            b.window_until = None
            self._active_ping_batch = None
            return None
        intent = classify_presence_reply(text)
        nids = list(b.notification_ids)
        b.window_until = None
        self._active_ping_batch = None
        if intent == "affirm":
            b.state = "released"
        elif intent == "defer":
            b.state = "deferred"
        elif intent == "dismiss":
            b.state = "released"
        else:
            b.state = "parked"
        return intent, nids

    def park_notifications(self, notification_ids: list[str]) -> None:
        """Park interrupted long-task summary notifications instead of losing them."""
        if not notification_ids:
            return
        for b in self._batches.values():
            if any(nid in b.notification_ids for nid in notification_ids):
                b.state = "parked"
                b.window_until = None
                if self._active_ping_batch == b.batch_id:
                    self._active_ping_batch = None
                return

    def parked_notification_ids(self) -> list[str]:
        out: list[str] = []
        for b in self._batches.values():
            if b.state in ("parked", "deferred"):
                out.extend(b.notification_ids)
        return out
