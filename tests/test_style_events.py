"""style_director.events: [laugh] is off in the deployment configs and can be turned back on per config."""

from __future__ import annotations

import pytest

from alicization.brain.style_director import (EVENTS, ModelStyleDirector, RenderContext, RuleStyleDirector,
                                               build_director, event_names)
from alicization.config import apply_zero_train_overrides, load_pipeline_config
from alicization.tts.multilingual_style import MultilingualStyle


def test_event_names():
    assert event_names(None) == EVENTS
    assert event_names(["cry", "sigh"]) == ("sigh", "cry")
    assert event_names([]) == ()
    with pytest.raises(ValueError):
        event_names(["giggle"])
    with pytest.raises(ValueError):
        event_names("laugh")


def _model(events):
    pred = lambda text: {"emotion": "joy", "emotion_prob": 0.9, "intensity": "medium", "events": ["laugh"]}  # noqa: E731
    return ModelStyleDirector(predictor=pred, events=events)


@pytest.mark.parametrize("make", [_model, lambda ev: RuleStyleDirector(events=ev)])
def test_laugh_filtered_in_both_directors(make):
    clause = "あはは、それは面白いね！"
    off = make(["sigh", "cry"]).render(clause, RenderContext())
    assert "[laugh]" not in off.text and "laugh" not in off.events and "あはは" in off.text
    on = make(None).render(clause, RenderContext())
    assert "[laugh]" in on.text and on.events == ["laugh"]


def test_rule_director_keeps_sigh():
    r = RuleStyleDirector(events=["sigh", "cry"]).render("はぁ…疲れたな。", RenderContext())
    assert r.events == ["sigh"] and r.text.startswith("[sigh]")


def test_build_director_passes_events():
    assert build_director({"type": "rules", "events": ["sigh"]}).events == ("sigh",)
    with pytest.raises(ValueError):
        build_director({"type": "rules", "events": ["giggle"]})


@pytest.mark.parametrize("name", ["deploy_v28_proactive_companion", "deploy_v28_tws", "deploy_rtx5090_local",
                                  "deploy_rtx5090_hybrid", "desk_v28_proactive_companion"])
def test_deploy_configs_have_no_laugh(name):
    cfg = load_pipeline_config(f"configs/pipeline/{name}.yaml")
    assert cfg["style_director"]["events"] == ["sigh", "cry"]
    ms = MultilingualStyle.from_config((cfg.get("tts") or {}).get("multilingual_style"))
    assert "laugh" not in ms.events


def test_zero_train_keeps_event_whitelist():
    out = apply_zero_train_overrides({"zero_train": True, "style_director": {"type": "model", "events": ["sigh"]}})
    assert out["style_director"]["type"] == "rules" and out["style_director"]["events"] == ["sigh"]
