"""A stop that names the talking (turn/stop_intent.py): the voice is to stop, not the work in the background."""

import pytest

from alicization.turn.stop_intent import detect_stop


@pytest.mark.parametrize("text", ["停停停！别说了，别说了。", "别说了", "别讲了别讲了", "闭嘴", "不想听了", "黙って",
                                  "言わなくていい", "stop talking", "be quiet"])
def test_a_stop_said_to_the_voice(text):
    it = detect_stop(text)
    assert it is not None and it.kind == "bare" and it.speech and it.to_dict()["speech"] is True


@pytest.mark.parametrize("text", ["停。", "停停停", "别查了", "停，别查了", "算了", "不用查了", "ストップ", "調べなくていい",
                                  "stop", "never mind", "取消"])
def test_a_stop_said_to_the_work(text):
    it = detect_stop(text)
    assert it is not None and it.kind == "bare" and not it.speech and "speech" not in it.to_dict()


def test_a_redirect_keeps_what_follows():
    it = detect_stop("别说了，给我讲讲黄仁勋")
    assert (it.kind, it.rest, it.speech) == ("redirect", "给我讲讲黄仁勋", True)
