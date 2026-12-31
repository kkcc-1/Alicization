"""Pipeline configuration loading (configs/pipeline/*.yaml).

A pipeline config is plain YAML with three conveniences:

* ``extends: <relative path>`` — the named file is loaded first and this file is deep-merged over it,
  so a local variant only has to state what differs (``configs/pipeline/local/*.yaml`` is git-ignored
  for voices and paths that must not be committed).
* ``${VAR}`` / ``${VAR:-default}`` in string values are expanded from the environment (scripts/env.sh).
* ``tts.voice_dir: <dir>`` names a directory holding ``ref.wav`` + ``ref.txt``; it is resolved to
  ``tts.reference_audio`` / ``tts.reference_text`` (and ``tts.voice_name`` = the directory name) at
  load time, so swapping the assistant's voice is one line.
"""

from __future__ import annotations

import os
import re
from typing import Any

import yaml

from alicization.core.controller import ControllerConfig
from alicization.turn.endpoint import EndpointConfig

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """Recursively expand ``${VAR}`` / ``${VAR:-default}`` in strings; undefined without default raises."""
    if isinstance(value, str):
        def sub(m: re.Match[str]) -> str:
            v = os.environ.get(m.group(1))
            if v is None:
                if m.group(2) is not None:
                    return m.group(2)
                raise KeyError(f"config references undefined environment variable ${{{m.group(1)}}}")
            return v
        return _VAR.sub(sub, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_voice_dir(tts: dict[str, Any]) -> dict[str, Any]:
    """``voice_dir`` -> ``reference_audio`` / ``reference_text`` / ``voice_name`` (explicit keys in the same
    file win over the directory)."""
    tts = dict(tts)
    vd = tts.pop("voice_dir", None)
    if not vd:
        return tts
    wav, txt = os.path.join(vd, "ref.wav"), os.path.join(vd, "ref.txt")
    if (not os.path.isfile(wav) or not os.path.isfile(txt)) and not os.path.isabs(vd):
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        alt_vd = os.path.join(repo_root, vd)
        alt_wav, alt_txt = os.path.join(alt_vd, "ref.wav"), os.path.join(alt_vd, "ref.txt")
        if os.path.isfile(alt_wav) and os.path.isfile(alt_txt):
            vd, wav, txt = alt_vd, alt_wav, alt_txt
    if not os.path.isfile(wav) or not os.path.isfile(txt):
        raise FileNotFoundError(f"voice_dir {vd} must contain ref.wav and ref.txt")
    tts.setdefault("reference_audio", wav)
    with open(txt, encoding="utf-8") as f:
        tts.setdefault("reference_text", f.read().strip())
    tts.setdefault("voice_name", os.path.basename(os.path.normpath(vd)))
    return tts


def _load_raw_pipeline_config(path: str, _seen: frozenset[str] = frozenset()) -> dict[str, Any]:
    path = os.path.abspath(path)
    if path in _seen:
        raise ValueError(f"config `extends` cycle at {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    cfg = expand_env(cfg)
    cfg.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    parent = cfg.pop("extends", None)
    if parent:
        base = _load_raw_pipeline_config(os.path.join(os.path.dirname(path), parent), _seen | {path})
        # If the child explicitly specifies tts.voice_dir (either another directory or null/empty to clear it),
        # drop inherited reference_audio/reference_text/voice_name so the child's voice_dir override takes effect
        # without requiring the parent's local voice_dir to exist on disk.
        child_tts = cfg.get("tts")
        if isinstance(child_tts, dict) and "voice_dir" in child_tts:
            base_tts = dict(base.get("tts") or {})
            base_tts.pop("reference_audio", None)
            base_tts.pop("reference_text", None)
            base_tts.pop("voice_name", None)
            base["tts"] = base_tts
        cfg = deep_merge(base, cfg)
    return cfg


def apply_zero_train_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Enforce a strict 100% zero-training runtime configuration when enabled.

    Triggered by top-level ``zero_train: true``, ``controller.zero_train: true``, or env
    ``ALICIZATION_ZERO_TRAIN=1``. Strips all self-trained small classifiers (``eou_textclf``,
    ``overlap_textclf``), self-trained ``style_tagger``, and fine-tuned TTS emotion LoRAs so every
    component runs purely on off-the-shelf public pretrained models + deterministic runtime policies.
    """
    env_flag = (os.environ.get("ALICIZATION_ZERO_TRAIN") or "").strip().lower() in ("1", "true", "yes", "on")
    ctrl_in = cfg.get("controller") if isinstance(cfg.get("controller"), dict) else {}
    enabled = bool(cfg.get("zero_train") or ctrl_in.get("zero_train") or env_flag)
    if not enabled:
        return cfg
    out = dict(cfg)
    out["zero_train"] = True
    ctrl = dict(ctrl_in)
    ctrl["zero_train"] = True
    ctrl["incomplete_model"] = None
    ctrl["turn_vote"] = None
    ctrl["tts_emotion"] = False
    oj = dict(ctrl.get("overlap_judge") or {}) if isinstance(ctrl.get("overlap_judge"), dict) else {}
    oj["model"] = None
    ctrl["overlap_judge"] = oj
    pp = dict(ctrl.get("pause_policy") or {}) if isinstance(ctrl.get("pause_policy"), dict) else {}
    if pp:
        pp["acoustic"] = None
        pp.setdefault("floor_without_model", True)
        ctrl["pause_policy"] = pp
    out["controller"] = ctrl
    sd_in = cfg.get("style_director") if isinstance(cfg.get("style_director"), dict) else {}
    out["style_director"] = {"type": "rules", "run_dir": None, "device": "cpu", "threads": 1, "min_prob": 0.45, "use_intensity": False}
    if "events" in sd_in:                   # the event whitelist is a deployment choice, not a trained component
        out["style_director"]["events"] = sd_in["events"]
    tts = dict(out.get("tts") or {}) if isinstance(out.get("tts"), dict) else {}
    ms = dict(tts.get("multilingual_style") or {}) if isinstance(tts.get("multilingual_style"), dict) else {}
    ms["tag_languages"] = []
    ms["voice_languages"] = []
    tts["multilingual_style"] = ms
    tts["base_only"] = True
    out["tts"] = tts
    return out


def load_pipeline_config(path: str, _seen: frozenset[str] = frozenset()) -> dict[str, Any]:
    cfg = _load_raw_pipeline_config(path, _seen)
    cfg = apply_zero_train_overrides(cfg)
    if "tts" in cfg and isinstance(cfg["tts"], dict):
        cfg["tts"] = resolve_voice_dir(cfg["tts"])
    return cfg


def controller_config_from(cfg: dict[str, Any]) -> ControllerConfig:
    c = dict(cfg.get("controller", {}))
    ep = EndpointConfig(**cfg.get("endpoint", {}))
    tts = cfg.get("tts", {})
    fields = {k: v for k, v in c.items() if k in ControllerConfig.__dataclass_fields__ and k != "endpoint"}
    # tts.voices: {zh: {voice_dir: ..., emotions: {joy: {voice_dir: ...}}}} - reference clip per reply language for
    # the multilingual TTS worker, optionally one per emotion (tts/multilingual_style.py)
    voices = {}
    for lang, v in (tts.get("voices") or {}).items():
        v = dict(v or {})
        emotions = v.pop("emotions", None) or {}
        v = resolve_voice_dir(v)
        voices[lang] = {"reference_audio": v.get("reference_audio"), "reference_text": v.get("reference_text")}
        if emotions:
            voices[lang]["emotions"] = {}
            for emo, ev in emotions.items():
                ev = resolve_voice_dir(dict(ev or {}))
                voices[lang]["emotions"][str(emo)] = {"reference_audio": ev.get("reference_audio"),
                                                      "reference_text": ev.get("reference_text")}
    fields.setdefault("voices", voices)
    # tts.readings: {written form: text for the Japanese voice} (tts/readings.py)
    fields.setdefault("tts_readings", {str(k): str(v) for k, v in (tts.get("readings") or {}).items()})
    # tts.readings_by_lang: optional per-language readings for tts_multilingual ({en: {...}, zh: {...}})
    rbl_raw = tts.get("readings_by_lang") or {}
    fields.setdefault("tts_readings_by_lang", {
        str(lang): {str(k): str(v) for k, v in (tbl or {}).items()}
        for lang, tbl in rbl_raw.items() if isinstance(tbl, dict)
    })
    # tts.multilingual_style: emotion / event tags for the multilingual voice (tts/multilingual_style.py)
    fields.setdefault("tts_multilingual_style", dict(tts.get("multilingual_style") or {}))
    # top-level ``personas`` is either {ja|zh|en: text} (per-language persona) or, with a ``dir`` key, the persona
    # catalog of the desk server (harness/prompting.py PersonaCatalog); only the language texts reach the controller
    personas = dict(cfg.get("personas") or {})
    if "dir" in personas:
        personas = {k: v for k, v in personas.items()
                    if k not in ("default", "fallback", "dir", "user_dir", "localized_card", "custom_max_chars") and isinstance(v, str)}
    raw_buf_ramp = tts.get("chunk_ramp_buffered")
    buf_ramp = tuple(int(x) for x in raw_buf_ramp) if raw_buf_ramp else None
    ramp_min_pre = int(tts.get("chunk_ramp_min_prebuffer_ms", 180))
    return ControllerConfig(persona=cfg.get("persona"), personas=personas,
                            reference_audio=tts.get("reference_audio"), style_director=cfg.get("style_director"),
                            reference_text=tts.get("reference_text"), default_emotion=tts.get("default_emotion"),
                            chunk_ramp=tuple(tts.get("chunk_ramp", (5, 10, 20))),
                            chunk_ramp_buffered=buf_ramp,
                            chunk_ramp_min_prebuffer_ms=ramp_min_pre,
                            endpoint=ep, **fields)
