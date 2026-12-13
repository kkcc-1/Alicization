"""Recognition confidence of a whole-turn transcription (controller.addressee.asr_conf, default off).

The feature: the mean log-probability of the text tokens Qwen3-ASR writes for the turn, in ``auto`` (the model
detects the language itself). Defined and frozen offline (./deploy,
CONF_FROZEN.json: ``auto`` pass, drop when mean < -0.4544); ``features`` here is the same computation as that
experiment's ``conf_run.features`` (calibration notes).

How it is obtained: vLLM's ``/v1/audio/transcriptions`` does not return per-token logprobs for Qwen3-ASR, so the ear
sends a second request for the same audio to ``/v1/chat/completions`` with ``logprobs``. The vLLM server must be
started with ``--chat-template configs/asr/qwen3_asr_chat_template.jinja``: it renders exactly the prompt of the
transcription endpoint (user turn = the audio, nothing else; no system turn; in ``auto`` no assistant prefix). The
chat template only changes the chat endpoint; transcriptions are rendered by the model's own prompt builder.

The request body holds only what the request needs (model, messages, temperature, max_tokens, logprobs and the
chat-template switch ``add_generation_prompt``) and never identity / session fields (``safety_identifier``,
``user``, ``conversation``, ``metadata``). Pure Python (no httpx here).
"""
from __future__ import annotations

import base64
from typing import Any

FORBIDDEN_FIELDS = ("safety_identifier", "user", "conversation", "metadata")
LANGNAME = {"en": "English", "zh": "Chinese", "ja": "Japanese"}
NAME2CODE = {v: k for k, v in LANGNAME.items()}
SPECIAL = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
ASR_TEXT = "<asr_text>"
LP_FLOOR = -100.0


# What the chat endpoint must render for one ``auto`` request (the transcription endpoint's prompt). Checked once per
# server through ``/tokenize`` (``template_probe``): a server started without our --chat-template renders Qwen3-ASR's
# own chat template (a system turn first), which would give a different feature without any error.
EXPECTED_PROMPT = "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"


def template_probe(model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two ``/tokenize`` bodies: the chat rendering of a placeholder user turn, and the expected prompt as plain text.
    The server renders the right prompt when both give the same token ids."""
    chat = {"model": model, "messages": [{"role": "user", "content": "x"}], "add_generation_prompt": True}
    plain = {"model": model, "prompt": EXPECTED_PROMPT, "add_special_tokens": False}
    return chat, plain


def chat_body(wav: bytes, model: str, max_tokens: int) -> dict[str, Any]:
    """The ``/v1/chat/completions`` body for one ``auto`` transcription with logprobs (WAV bytes of the turn)."""
    msgs = [{"role": "user", "content": [{"type": "input_audio",
                                          "input_audio": {"data": base64.b64encode(wav).decode("ascii"),
                                                          "format": "wav"}}]}]
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": int(max_tokens), "logprobs": True,
            "add_generation_prompt": True}
    assert not any(k in body for k in FORBIDDEN_FIELDS)
    return body


def features(resp: dict[str, Any]) -> dict[str, Any]:
    """Text-token confidence of an ``auto`` chat response (vLLM OpenAI shape, ``choices[0].logprobs.content``).

    Text tokens: the tokens after the first ``<asr_text>`` token (the ``language Xxx`` head is not text), special
    tokens and whitespace-only tokens left out, each logprob floored at -100. No ``<asr_text>`` token: every
    non-special token counts (as offline). ``mean_logprob`` is None when there is no text token."""
    ch = resp["choices"][0]
    content = (ch.get("message") or {}).get("content") or ""
    toks = [(t["token"], t["logprob"]) for t in ((ch.get("logprobs") or {}).get("content") or [])]
    toks = [(t, lp) for t, lp in toks if t not in SPECIAL]
    det, tag_lp = None, None
    idx = next((i for i, (t, _) in enumerate(toks) if t == ASR_TEXT), None)
    if idx is not None:
        head = "".join(t for t, _ in toks[:idx]).strip()
        name = head[len("language"):].strip() if head.startswith("language") else head
        det = NAME2CODE.get(name, name or None)
        tag_lp = toks[1][1] if idx >= 2 else None
        toks = toks[idx + 1:]
    text = content.rsplit(ASR_TEXT, 1)[1] if ASR_TEXT in content else content
    lps = [max(float(lp), LP_FLOOR) for t, lp in toks if t.strip()]
    return {"text": text.strip(), "n_tok": len(lps), "mean_logprob": (sum(lps) / len(lps)) if lps else None,
            "min_logprob": min(lps) if lps else None, "language": det, "lang_tag_logprob": tag_lp,
            "finish": ch.get("finish_reason")}


def is_low(mean_logprob: float | None, theta: float) -> bool:
    """The rule: a confidence below ``theta`` (strictly) is low; no confidence is never low."""
    return mean_logprob is not None and mean_logprob < theta
