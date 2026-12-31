"""A clause's frame limit and what counts as an interjection (tts/length.py), and the segmenter's use of it."""

from alicization.brain.clauses import ClauseSegmenter
from alicization.tts.length import FRAMES_PER_S, frame_cap, is_short, spoken_units


def seconds(text):
    return frame_cap(text) / FRAMES_PER_S


def test_an_interjection_gets_a_second_or_two_and_not_the_workers_eighteen():
    for text in ("好嘞，", "哈哈对，", "啊？", "はい、", "Okay,"):
        assert is_short(text), text
        assert seconds(text) <= 2.6, text


def test_real_speech_keeps_about_twice_the_time_it_takes():
    # (measured on the deployed voice: 0.2-0.35 s a character)
    for text, said in (("好嘞，第四页我来做，", 1.76), ("太好了，那我接着做下一页，", 2.4), ("I'm so sorry to hear that.", 1.6),
                       ("申し訳ございません。", 1.5), ("直径是12,742千米。", 2.8)):
        assert not is_short(text), text
        assert seconds(text) >= 1.8 * said, text


def test_units_count_digits_double_and_a_tag_as_a_sound_of_its_own():
    assert spoken_units("好嘞") == 2
    assert spoken_units("2026") == 8
    assert abs(spoken_units("Okay") - 4 / 3) < 1e-9
    assert spoken_units("[sigh]唉") == 5
    assert spoken_units("～！…") == 0
    assert frame_cap("") >= 24
    assert frame_cap("好" * 200, limit=400) == 400


def fragments(pieces):
    seg, out = ClauseSegmenter(), []
    for text, n in pieces:
        out += [f.text for f in seg.push(text, n)]
    return out + [f.text for f in seg.flush() if f.text]


def test_the_first_fragment_is_never_a_bare_interjection():
    # one streamed piece of eight tokens used to be cut at its first comma, however little stood before it
    assert fragments([("好嘞，第四页我来做，", 8), ("稍等一下下。", 5)]) == ["好嘞，第四页我来做，", "稍等一下下。"]
    assert fragments([("哈哈对，我没说赚钱，", 9), ("你听错啦。", 4)])[0] == "哈哈对，我没说赚钱，"
    assert fragments([("Sure, I can do that, ", 8), ("one moment.", 3)])[0] == "Sure, I can do that,"


def test_the_first_fragment_is_still_cut_early_when_it_says_something():
    assert fragments([("没问题呀，我这就去做，", 8), ("稍等。", 2)])[0] == "没问题呀，"
    assert fragments([("好嘞好嘞，马上就来。", 8)]) == ["好嘞好嘞，", "马上就来。"]


def test_a_tag_does_not_make_a_clause_long_enough_for_an_emotion():
    from alicization.tts.length import frame_cap, is_short
    assert is_short("[laugh]哈哈对，") and is_short("(sighing)嗯，") and not is_short("[laugh]这个主意真不错，")
    assert frame_cap("[laugh]哈哈对，") > frame_cap("哈哈对，")                  # ... but it is given time to sound
