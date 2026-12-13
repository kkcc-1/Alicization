"""Deterministic parse and resolution of a spelled-out correction (controller.repair, internal architecture).

``parse(text, lang)`` (regular expressions only, any environment) finds the forms

  zh  「W的C」「W那个C」「C，W的C」 (char)      「X字旁的(那个)C」 (radical -> char)   「弓长张」 (3 hanzi -> char)
      「不是A，是B」「A不对，是B」 (replace)   「我是说 / 我说的是 / 我问的是 B」 (phrase)   「Osaka 的那个大阪」 (phrase)
      a short utterance that is only a name, maybe repeated (「吴老师。吴老师。」, phrase)
  ja  「WのC」「木へんの杉」 (char)   「AじゃなくてB」「AではなくB」 (replace)   「…と書いてB」「WってかくC」 (phrase / char)
      「…ほうの、B」「漢字のB」 (phrase)   a short name-only utterance (phrase)
  both: a restatement of the whole request with one word changed (restate)

and ``Resolver.resolve(request, text, lang)`` (needs the reading libraries: envs/earfix) turns them into the corrected
request:

1. char hints: the ear may have written the carrier word W with the wrong same-reading character (「山树的山」 for
   「杉树的杉」); for Chinese the character C is replaced by the same-pinyin character that makes W a frequent word
   (jieba frequencies), then the same-pinyin character of the request is replaced by it (「五藏小山」 -> 「五藏小杉」).
   Japanese (and Chinese without a same-reading character in the request): lexicon entries that contain C (or whose
   reading contains C's reading) and read close to a window of the request (「武蔵小山」 -> 「武蔵小杉」).
2. phrase / replace hints: the request window that reads closest to B is replaced by B; when B reads the same as
   that window and is written the same (the ear cannot tell 「武藏小山」 from 「武藏小杉」), the other lexicon entry
   with that reading is taken, if there is exactly one.
3. the changed window is normalised against the lexicons (the gazetteer layer): an entry with the same reading that
   shares most characters (「五藏小杉」 -> 「武藏小杉」, the Chinese writing of 武蔵小杉).

``unique`` is False when the resolution had to choose among several equally good answers (an "unsure" signal for the
optional DeepSeek escalation, controller.repair.escalate). Nothing here calls a model.
"""
# (2026-11-16, fifth round) the code lives in parse.py (hints, readings), resolve.py (candidates) and policy.py (the
# checks); this module re-exports all of it, private names included, so imports of repair.hint keep working.
from .parse import *  # noqa: F401,F403
from .resolve import *  # noqa: F401,F403
from .policy import *  # noqa: F401,F403
