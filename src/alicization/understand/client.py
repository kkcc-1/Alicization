"""Async client for understanding / ASR ("brain" and "ear") UDS workers.

Supports streaming ``respond``, ``transcribe``, ``phrase``, ``confidence``, and out-of-band ``cancel``.
"""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alicization.audio import f32_to_pcm16
from alicization.ipc.uds import WorkerClient


@dataclass
class Clause:
    text: str
    index: int
    tokens: int
    ms: float
    final: bool = False


@dataclass
class RespondResult:
    text: str = ""
    text_raw: str = ""
    cancelled: bool = False
    timing: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    # Tool calling: ``tool_calls`` holds [{id, name, arguments}] from ``done`` or streamed ``tool_call`` frames.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call: dict[str, Any] | None = None
    finish_reason: str | None = None
    # Cascade brains (brain/openai_worker.py) transcribe the turn and return it in ``done``
    # (``transcript_source``: asr | request); ``timing`` also carries ``asr_ms`` / ``llm_first_token_ms``.
    transcript: str | None = None
    transcript_source: str | None = None
    # ``transcript_status`` (ok | unclear) and ``transcript_meta`` (language, chars, audio_s, retried; no text).
    transcript_status: str | None = None
    transcript_meta: dict[str, Any] | None = None
    # Optional ``stop_intent`` payload ({kind, phrase, rest}) when bare stop or redirect triggers.
    stop_intent: dict[str, Any] | None = None
    # Language reported by ``transcribe`` / ``phrase`` (ja | zh | en), or None if unreported.
    language: str | None = None
    # Optional transcript-recovery metadata; None when unused.
    earfix: dict[str, Any] | None = None
    # Token usage reported by OpenAI-compatible chat backends (prompt_tokens, completion_tokens, details...); None if omitted.
    usage: dict[str, Any] | None = None
    # Streamed reasoning/thinking text returned by thinking-mode backends (e.g. DeepSeek reasoning_content).
    reasoning: str = ""


class UnsupportedOp(RuntimeError):
    """The worker does not implement the requested op."""


class UnderstandClient:
    def __init__(self, socket_path: str):
        self._c = WorkerClient(socket_path)
        self.socket_path = socket_path

    async def connect(self, retries: int = 50, delay: float = 0.2) -> None:
        await self._c.connect(retries=retries, delay=delay)

    async def connect_once(self) -> None:
        """One attempt, no retry loop (availability probes)."""
        await self._c.connect(retries=1, delay=0.0)

    def connected(self) -> bool:
        """The connection is open (its reader task has not ended on EOF / reset / close)."""
        pump = getattr(self._c, "_pump", None)
        return pump is not None and not pump.done()

    def close(self) -> None:
        self._c.close()

    @staticmethod
    def _audio_fields(audio16k: np.ndarray | None) -> dict[str, Any]:
        if audio16k is None:
            return {}
        return {"audio_b64": base64.b64encode(f32_to_pcm16(audio16k)).decode("ascii"),
                "sample_rate": 16000}

    async def respond(self, audio16k: np.ndarray | None, history: list[dict[str, str]],
                      persona: str | None = None, user_text: str | None = None,
                      max_new_tokens: int = 96, sampling: dict[str, Any] | None = None,
                      first_fragment_tokens: int = 8, rid: str | None = None, language: str = "ja",
                      reminder: str | None = None, reminder_position: str = "before_user",
                      tools: str | list[dict[str, Any]] | None = None, items: list[dict[str, Any]] | None = None,
                      followup: list[dict[str, str]] | None = None, assistant_prefix: str | None = None,
                      suppress_audio_tokens: bool = False, asr_language: str | None = None,
                      unclear_reply: str | None = None, asr_prior: dict[str, Any] | None = None,
                      early_transcript: bool = False, stop_reply: str | None = None,
                      stop_redirect: str | None = None, tool_choice: Any = None,
                      earfix: dict[str, Any] | None = None, addressee_frames: bool = False,
                      bare_retry: bool = False, cut_switch: dict[str, Any] | None = None,
                      asr_conf: bool = False, asr_conf_all: bool = False,
                      persona_guard: dict[str, Any] | None = None,
                      ctx_patch: dict[str, Any] | None = None
                      ) -> AsyncIterator[Clause | RespondResult | dict[str, Any]]:
        """Yields ``dict(event="first_token")``, ``Clause`` items, other event dicts (e.g.
        ``{event: "tool_call", id, name, arguments}``) and finally ``RespondResult``.
        Pass ``rid`` (any unique string) to be able to ``cancel(rid)`` while streaming.
        ``language`` (ja | zh | en) is the reply language: it only controls output normalisation
        in the worker; the persona text must ask for that language. ``reminder`` is a short system
        turn placed right before the current user turn (see the worker).

        Optional, sent only when set (old workers ignore them):
          ``tools``     OpenAI function list (a JSON string is parsed first); the worker may stream
                        ``{event: "tool_call", call_id, name, arguments}`` frames (``call_id``, not ``id``:
                        ``id`` is the IPC request id of every frame) and returns ``tool_calls``
                        ([{id, name, arguments}]) / ``finish_reason`` in ``done``.
          ``items``     typed history (user / assistant / tool_call / tool_result / notification); when
                        given the worker uses it instead of ``history``.
          ``followup``  turns placed after the current user turn (roles ``assistant`` / ``input``) for
                        injecting tool/lookup results.
          ``asr_language``  language a cascade brain transcribes the turn in (default: ``language``).
          ``unclear_reply`` what a cascade brain says when the turn cannot be transcribed (persona card's line;
                        default: the worker's fixed line for ``language``).
          ``asr_prior``  short-utterance language prior for a cascade brain's transcription (asr/prior.py:
                        ``{language, max_audio_s, max_chars}``).
          ``early_transcript``  a cascade brain sends ``{event: "transcript", text, status}`` as soon as it has
                        transcribed the turn, before the LLM call (harness ``stale_results.stop_phrases``).
          ``stop_reply`` what a cascade brain says, instead of calling the LLM, when the turn is only "stop"
                        (turn/stop_intent.detect_stop kind ``bare``); ``done`` then carries ``stop_intent``.
          ``stop_redirect`` ``rest``: for a stop followed by a request (kind ``redirect``) a cascade brain gives the
                        LLM only what follows the stop words (``done.stop_intent`` set; the transcript stays whole).
          ``earfix``    a cascade brain asks the earfix worker (``socket``, ``timeout_ms``, persona / user / session /
                        prev / context) to recover misheard terms in what the LLM reads; ``done.earfix`` reports it.
          ``addressee_frames``  (with ``early_transcript``) the early ``transcript`` frame also comes for an unclear /
                        empty transcript (``status`` unclear | empty), and ``{event: "transcript_fixed", text}`` follows
                        when earfix changed what the LLM reads (controller.addressee).
          ``tool_choice``  OpenAI ``tool_choice`` for a request with tools (default: the worker's ``auto``); the
                        audio-brain co-pilot forces a named function when the model wrote the tool's name as text.
          ``bare_retry``  retry once when the whole reply is a bare echo or ends at a comma (brain/echo_guard.py).
          ``cut_switch``  {note, pending}: add a topic-switch reminder when user speech over a cut-off reply carries new content.
          ``asr_conf``  (controller.addressee.asr_conf) emit one ``{event: "asr_conf", status, mean_logprob, ...}`` frame.
          ``asr_conf_all``  include ``asr_conf`` metadata for empty or replaced transcripts as well.
        Optional backend extensions: ``reminder_position``, ``assistant_prefix``, ``suppress_audio_tokens``."""
        fields = self._audio_fields(audio16k)
        fields.update(history=history, persona=persona, user_text=user_text, language=language,
                      max_new_tokens=max_new_tokens, first_fragment_tokens=first_fragment_tokens)
        if reminder:
            fields["reminder"] = reminder
            if reminder_position != "before_user":
                fields["reminder_position"] = reminder_position
        if sampling:
            fields["sampling"] = sampling
        if tools:
            fields["tools"] = json.loads(tools) if isinstance(tools, str) else tools
        if items is not None:
            fields["items"] = items
        if followup:
            fields["followup"] = followup
        if assistant_prefix:
            fields["assistant_prefix"] = assistant_prefix
        if suppress_audio_tokens:
            fields["suppress_audio_tokens"] = True
        if asr_language:
            fields["asr_language"] = asr_language
        if unclear_reply:
            fields["unclear_reply"] = unclear_reply
        if asr_prior:
            fields["asr_prior"] = asr_prior
        if early_transcript:
            fields["early_transcript"] = True
        if stop_reply:
            fields["stop_reply"] = stop_reply
        if stop_redirect:
            fields["stop_redirect"] = stop_redirect
        if tool_choice:
            fields["tool_choice"] = tool_choice
        if earfix:
            fields["earfix"] = earfix
        if addressee_frames:
            fields["addressee_frames"] = True
        if bare_retry:
            fields["bare_retry"] = True
        if cut_switch:
            fields["cut_switch"] = cut_switch
        if asr_conf:
            fields["asr_conf"] = True
        if asr_conf_all:
            fields["asr_conf_all"] = True
        if persona_guard:
            fields["persona_guard"] = persona_guard
        if ctx_patch:
            fields["ctx_patch"] = ctx_patch
        streamed_calls: list[dict[str, Any]] = []
        async for item in self._c.request("respond", rid=rid, **fields):
            if not isinstance(item, dict):
                continue
            if item.get("done"):
                calls = list(item.get("tool_calls") or streamed_calls)
                legacy = item.get("tool_call")
                yield RespondResult(text=item.get("text", ""), text_raw=item.get("text_raw", ""),
                                    cancelled=bool(item.get("cancelled")), timing=item.get("timing", {}),
                                    error=item.get("error"), tool_calls=calls,
                                    tool_call=legacy if legacy is not None else (calls[0] if calls else None),
                                    finish_reason=item.get("finish_reason"), transcript=item.get("transcript"),
                                    transcript_source=item.get("transcript_source"),
                                    transcript_status=item.get("transcript_status"),
                                    transcript_meta=item.get("transcript_meta"),
                                    stop_intent=item.get("stop_intent"), earfix=item.get("earfix"),
                                    usage=item.get("usage"),
                                    reasoning=str(item.get("reasoning") or ""))
                return
            ev = item.get("event")
            if ev == "tool_call":
                # On the wire every frame's ``id`` is the IPC request id, so the worker sends the tool-call id
                # as ``call_id``; callers get the plan's shape {event, id, name, arguments}.
                call = {"id": item.get("call_id"), "name": item.get("name"), "arguments": item.get("arguments")}
                streamed_calls.append(call)
                yield {"event": "tool_call", **call}
            elif ev == "clause":
                yield Clause(item["text"], item["index"], item.get("tokens", 0), item.get("ms", 0.0),
                             bool(item.get("final")))
            else:
                yield item

    async def respond_batch(self, items: list[dict[str, Any]], sampling: dict[str, Any] | None = None,
                            max_new_tokens: int = 96, language: str = "ja") -> dict[str, Any]:
        """Optional batched text-input decode op for workers that implement ``respond_batch``.
        ``items``: [{persona, history, user_text, reminder?, reminder_position?}].
        Returns {results: [{text, text_raw, prompt_tokens, new_tokens}], timing, error?}.
        Raises ``UnsupportedOp`` when unsupported."""
        fields: dict[str, Any] = {"items": items, "max_new_tokens": max_new_tokens, "language": language}
        if sampling:
            fields["sampling"] = sampling
        r = await self._c.call("respond_batch", **fields)
        if str(r.get("error") or "").startswith("unknown op"):
            raise UnsupportedOp(r["error"])
        return r

    async def transcribe(self, audio16k: np.ndarray, max_new_tokens: int = 160, language: str = "ja") -> RespondResult:
        r = await self._c.call("transcribe", max_new_tokens=max_new_tokens, language=language,
                               **self._audio_fields(audio16k))
        return RespondResult(text=r.get("text", ""), text_raw=r.get("text_raw", ""),
                             timing=r.get("timing", {}), error=r.get("error"), language=r.get("language"))

    async def phrase(self, audio16k: np.ndarray, max_new_tokens: int = 16, language: str = "ja") -> RespondResult:
        r = await self._c.call("phrase", max_new_tokens=max_new_tokens, language=language, **self._audio_fields(audio16k))
        return RespondResult(text=r.get("text", ""), text_raw=r.get("text_raw", ""),
                             timing=r.get("timing", {}), error=r.get("error"), language=r.get("language"))

    async def cancel(self, request_id: str) -> None:
        await self._c.cancel(request_id)

    async def patch(self, request_id: str, **fields: Any) -> None:
        await self._c.patch(request_id, **fields)

    async def ping(self) -> bool:
        r = await self._c.call("ping")
        return bool(r.get("pong"))
