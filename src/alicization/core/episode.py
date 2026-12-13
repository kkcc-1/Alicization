"""One interruption / one sentence cut by pauses = one Episode (controller.addressee.split, internal architecture).

Step 1 of the migration (./deploy, 11-17 07:00 JST): a side ledger only.
The controller tells it what happens to each piece (turn end, transcript, its own verdict, the verdict that acted,
stops, history / memory effects); it keeps one record per episode and logs it. Nothing reads it back: no decision,
reply, history or memory consumer depends on it yet. It exists only while the split keys are on.

Grouping (what the later owner will hold): a piece joins the open episode when it begins within ``window_s`` of
the previous piece's end, or while the same held reply is still held; otherwise it opens a new one. Versions count
content changes (a piece added, a transcript arrived or was corrected). The absolute deadline is the first piece's
turn end + ``cap_s``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

STATES = ("COLLECTING", "PLANNED", "COMMITTED", "CLOSED", "ABORTED")


@dataclass
class Piece:
    turn_id: str
    t_end: float                         # monotonic time of the turn end
    start_sample: int | None = None
    end_sample: int | None = None
    voiced_s: float = 0.0
    during_her: bool = False
    text: str | None = None              # None = not transcribed yet
    status: str | None = None            # ok | empty | unclear
    text_version: int = 0
    proposal: dict[str, Any] | None = None    # this piece's own verdict (a proposal from step 2 on)
    acted: dict[str, Any] | None = None       # the verdict that acted for it (its own or the joint one)


@dataclass
class Episode:
    eid: int
    t_open: float
    deadline: float
    hold_ref: Any = None                 # identity of the held reply this episode was said over (None = none)
    stop_gen: int = 0
    state: str = "COLLECTING"
    version: int = 0
    pieces: list[Piece] = field(default_factory=list)
    final: dict[str, Any] | None = None
    confirmed_pause: bool = False
    effects: list[dict[str, Any]] = field(default_factory=list)

    def piece(self, turn_id: str) -> Piece | None:
        return next((p for p in self.pieces if p.turn_id == turn_id), None)

    def summary(self) -> dict[str, Any]:
        return {"eid": self.eid, "state": self.state, "version": self.version, "stop_gen": self.stop_gen,
                "held": self.hold_ref is not None, "confirmed_pause": self.confirmed_pause,
                "pieces": [{"turn_id": p.turn_id, "text": p.text, "status": p.status, "v": p.text_version,
                            "proposal": (p.proposal or {}).get("decision"), "acted": (p.acted or {}).get("decision")}
                           for p in self.pieces],
                "final": (self.final or {}).get("decision"), "effects": len(self.effects)}


class EpisodeLedger:
    """Side record of the episodes of one session. ``log(kind, **fields)`` is the session log."""

    def __init__(self, *, window_s: float, cap_s: float, log: Callable[..., None], keep: int = 16):
        self.window_s = window_s
        self.cap_s = cap_s
        self._log = log
        self._ids = itertools.count(1)
        self.episodes: list[Episode] = []
        self.by_turn: dict[str, Episode] = {}
        self.keep = keep
        self.stop_gen = 0

    # ---------------------------------------------------------------- inputs
    def on_turn(self, turn_id: str, now: float, *, start_sample: int | None, end_sample: int | None,
                voiced_s: float, during_her: bool, hold_ref: Any) -> Episode:
        ep = self.episodes[-1] if self.episodes else None
        p = Piece(turn_id=turn_id, t_end=now, start_sample=start_sample, end_sample=end_sample, voiced_s=voiced_s,
                  during_her=during_her)
        joins = False
        if ep is not None and ep.state not in ("CLOSED", "ABORTED") and ep.stop_gen == self.stop_gen:
            if hold_ref is not None and ep.hold_ref is hold_ref:
                joins = True
            last = ep.pieces[-1] if ep.pieces else None
            if (last is not None and last.end_sample is not None and start_sample is not None
                    and 0 <= (start_sample - last.end_sample) / 16000.0 <= self.window_s):
                joins = True
        if not joins:
            if ep is not None and ep.state not in ("CLOSED", "ABORTED"):
                ep.state = "CLOSED"
            ep = Episode(eid=next(self._ids), t_open=now, deadline=now + self.cap_s, hold_ref=hold_ref,
                         stop_gen=self.stop_gen)
            self.episodes.append(ep)
            del self.episodes[:-self.keep]
        ep.pieces.append(p)
        ep.version += 1
        if ep.state == "PLANNED":
            ep.state = "COLLECTING"
        self.by_turn[turn_id] = ep
        for k in list(self.by_turn)[:-4 * self.keep]:
            del self.by_turn[k]
        self._log("episode.piece", eid=ep.eid, turn_id=turn_id, version=ep.version, pieces=len(ep.pieces),
                  held=hold_ref is not None)
        return ep

    def on_transcript(self, turn_id: str, text: str | None, status: str | None, source: str) -> None:
        ep = self.by_turn.get(turn_id)
        p = ep.piece(turn_id) if ep is not None else None
        if p is None:
            return
        if p.text == (text or "") and p.status == status:
            return
        p.text, p.status = (text or ""), status
        p.text_version += 1
        ep.version += 1
        self._log("episode.transcript", eid=ep.eid, turn_id=turn_id, source=source, status=status,
                  version=ep.version)

    def on_proposal(self, turn_id: str, decision: dict[str, Any]) -> None:
        ep = self.by_turn.get(turn_id)
        p = ep.piece(turn_id) if ep is not None else None
        if p is None:
            return
        p.proposal = dict(decision)
        if all(x.proposal is not None for x in ep.pieces) and ep.state == "COLLECTING":
            ep.state = "PLANNED"
        self._log("episode.proposal", eid=ep.eid, turn_id=turn_id, decision=decision.get("decision"),
                  superseded_by=decision.get("superseded_by"), version=ep.version)

    def on_acted(self, turn_id: str, decision: dict[str, Any], *, pause: bool = False) -> None:
        """The verdict the controller acted on for this turn (and the turns it joined)."""
        ep = self.by_turn.get(turn_id)
        if ep is None:
            return
        ids = {turn_id, *([decision["joined"]] if decision.get("joined") else [])}
        for p in ep.pieces:
            if p.turn_id in ids:
                p.acted = dict(decision)
        ep.final = dict(decision)
        ep.state = "COMMITTED"
        if pause:
            ep.confirmed_pause = True
        self._log("episode.acted", eid=ep.eid, turn_id=turn_id, decision=decision.get("decision"),
                  joined=decision.get("joined"), version=ep.version, pause=pause)

    def on_effect(self, turn_id: str, kind: str, **fields: Any) -> None:
        ep = self.by_turn.get(turn_id)
        if ep is None:
            return
        ep.effects.append({"turn_id": turn_id, "kind": kind, **fields})

    def on_stop(self) -> None:
        self.stop_gen += 1
        ep = self.episodes[-1] if self.episodes else None
        if ep is not None and ep.state not in ("CLOSED", "ABORTED", "COMMITTED"):
            ep.state = "ABORTED"
        self._log("episode.stop", stop_gen=self.stop_gen, eid=ep.eid if ep is not None else None)

    def close(self) -> list[dict[str, Any]]:
        out = [ep.summary() for ep in self.episodes]
        for ep in self.episodes:
            if ep.state not in ("CLOSED", "ABORTED"):
                ep.state = "CLOSED"
        return out
