"""Spoken math: formulas in the answer stream become text TTS can read.

The first stage after UTF-8 decoding in the commit path (``dual.answer``), so the spoken
form is what TTS reads, the ledger records and later A contexts contain.

- LaTeX between ``\\(`` and ``\\)`` or ``\\[`` and ``\\]`` is held until its closer arrives
  (or until it grows past ``hold_chars``, or the answer ends) and then read out as a whole:
  ``\\frac{a}{b}`` (and the short ``\\frac ab``) becomes "b分之a" for simple parts and
  "a除以b" otherwise; ``\\div``, ``\\times``, ``+``, ``-``, ``=`` and comparisons become
  words, and an integer over an integer (``5/12``) "12分之5"; ``\\left`` / ``\\right`` / spacing
  commands are dropped; ``x^2`` becomes "x的平方".
- Outside LaTeX only unambiguous arithmetic between numbers is read out: ``1/6`` becomes
  "6分之1", ``×``, ``÷``, ``=``, ``+``, `` - `` between numbers become words (the operator
  alone: spaces stay, so a piece boundary never changes the result) and ``公里/小时`` becomes
  "公里每小时". A number (with an operator after it), a ``/``, ``×``, ``÷`` or ``√`` at the end
  of a piece waits for its next character.
- The words follow the answer's own language (``MathSpeech``, ``first_signal``): an English
  answer gets "1 over 6", "times", "divided by", "plus", "minus", "equals", "x squared",
  "square root of", ... (``ENGLISH``, ``speak_plain``). Formulas are always worked out in the
  Chinese words, whose order and characters the structural checks rely on; for English only
  the order of fractions and powers differs, and ``speak_latex`` puts the words in English
  at the end.

``$`` is not treated as a math delimiter (it may be a currency sign).
"""

from __future__ import annotations

import re

from alicization.brain.tws.mathenglish import english

OPENERS = {"\\(": "\\)", "\\[": "\\]"}
WORDS = [  # LaTeX commands and symbols, longest first where prefixes overlap
    ("\\times", "乘"), ("\\cdot", "乘"), ("\\div", "除以"), ("\\neq", "不等于"), ("\\ne", "不等于"),
    ("\\approx", "约等于"), ("\\leq", "小于等于"), ("\\le", "小于等于"), ("\\geq", "大于等于"),
    ("\\ge", "大于等于"), ("\\pm", "正负"), ("\\%", "%"), ("\\infty", "无穷大"), ("\\pi", "π"),
]
DROP = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg|displaystyle|textstyle|limits)(?![A-Za-z])|\\[,;:! ]"
                  r"|\\q?quad(?![A-Za-z])|&")
TEXT_CMD = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}")
SIMPLE = re.compile(r"^[A-Za-z0-9.π]+$")
# whole numbers only (not part of a word, a decimal or a number with thousands separators)
PLAIN_FRACTION = re.compile(r"(?<![A-Za-z0-9_./^√])(?<!\^ )(?<!\d,)(?<![eE][+-])(\d+)[ \t]*/[ \t]*(\d+)"
                            r"(?![A-Za-z0-9_/])(?!\.\d)(?!,\d)(?![ \t]*[/^%*⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺])")  # not after a "/" either (checked in speak_plain)
# what ends right before a sign (otherwise "+" / "-" add / subtract)
FUNCTION_NAMES = r"sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|log|ln|lg|exp"
FUNCTIONS = r"\\(?:" + FUNCTION_NAMES + ")"
SIGN_AFTER = re.compile(r"(?:^|[=+\-*/(<>,^_{\[（]|乘|除以|等于|小于|大于|正负)\s*$")
OPERATOR_NAME = re.compile(r"\\operatorname\*?\s*\{\s*(" + FUNCTION_NAMES + r")\s*\}")
ZH = re.compile(r"[\u3400-\u9fff\u3000-\u303f，。！？；：]")  # Chinese text (the answer's language, ``first_signal``)
SIGNAL = re.compile(f"({ZH.pattern})|[A-Za-z]{{2}}")
FUNCTION_NAME = re.compile(r"(?:" + FUNCTIONS + r"|为底的对数)$")  # \log_2 once spoken
SCRIPT_TOKEN = re.compile(r"[\^_]\s*(?:\\[A-Za-z]+|[^\s{}\\])$")


def function_end(text: str) -> bool:
    """Whether ``text`` ends with a function and its sub- and superscripts (\\sin^2, \\log_2,
    \\sin^{\\frac{1}{\\sqrt{2}}}, braces balanced at any depth): what follows is its argument."""
    t = text.rstrip()
    while True:
        if t.endswith("}"):
            depth, k = 0, len(t) - 1
            while k >= 0:
                depth += {"}": 1, "{": -1}.get(t[k], 0)
                if depth == 0:
                    break
                k -= 1
            head = t[:max(k, 0)].rstrip()
            if k < 0 or not head.endswith(("^", "_")):
                return False
            t = head[:-1].rstrip()
        elif m := SCRIPT_TOKEN.search(t):
            t = t[:m.start()].rstrip()
        else:
            return bool(FUNCTION_NAME.search(t))
CIRC = r"\^\s*(?:\{\s*\\circ\s*\}|\\circ(?![A-Za-z]))"  # ^\circ or ^{\circ}: only its own braces
DEGREES = [(re.compile(CIRC + r"\s*(?:\\(?:mathrm|text)\s*\{\s*C\s*\}|C(?![A-Za-z]))"), "摄氏度"), (re.compile(CIRC), "度")]
LOG_BASE = re.compile(r"\\log\s*_\s*(?:\{([^{}]*)\}|([^\s{}\\]))")  # \log_2 x: 以2为底的对数 x
AFTER_NUM = r"(?:(?<=[\d.)）])|(?<=[\d.)）] ))"  # an operand, then at most one space
PLAIN_OPS = [  # the operator only, (Chinese, English); the lookbehinds see at most two characters back
    (re.compile(r"×"), ("乘", "times")), (re.compile(r"÷"), ("除以", "divided by")),
    (re.compile(r"(?<=[ \t])\+(?=[ \t])"), ("加", "plus")),  # 25元 + 2元 = 27元
    (re.compile(r"(?<=[ \t])=(?=[ \t])"), ("等于", "equals")),
    (re.compile(rf"{AFTER_NUM}=(?=[ \t]*[\d(（])"), ("等于", "equals")),
    (re.compile(rf"{AFTER_NUM}\+(?=[ \t]*[\d(（])"), ("加", "plus")),
    (re.compile(r"(?<=[\d.)）] )[-−](?= [\d(（])"), ("减", "minus")),  # (U+2212 too)
    (re.compile(r"(?<=[\u4e00-\u9fff])/(?=[小分秒天周月年人个次件斤公千克升吨米])"), ("每", "per")),  # 公里/小时
    (re.compile(r"√"), ("根号", "square root of")),
    (re.compile(r"(?<=[\dA-Za-z)）])[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+"), None),  # 10²³: the whole run (``_superscript``)
]
SUPERS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
DIGITS = "0123456789"
TAIL_CHARS = frozenset("0123456789.,()（） \t/×÷=+*-−" + SUPERS)


def tail_start(s: str, prev: str = "") -> int:
    """Start of the end of ``s`` that may still join the next piece into a pattern: a run of
    numbers, brackets, spaces and operators that begins with a number or bracket, a backslash
    or ``/`` that the next character decides, and a superscript run, ``√``, ``×`` or ``÷`` right
    before it (English puts a space after them unless the next character is one; one linear
    scan). ``prev``: the text released before ``s``."""
    end = len(s) - 1 if s.endswith("\\") else len(s)
    i = end
    while i > 0 and s[i - 1] in TAIL_CHARS:
        i -= 1
    if i == 0 and end and prev[-1:] and (prev[-1].isdigit() or prev[-1] in ".)）"):
        return 0
    while i < end:
        before = s[i - 1] if i > 0 else prev[-1:]
        if s[i] in DIGITS and before and before.isascii() and (before.isalpha() or before in "_."):
            while i < end and (s[i] in DIGITS or s[i] == "."):  # part of a word (IPv4), not a number
                i += 1
        elif s[i] in DIGITS or s[i] in "()（）":  # (str.isdigit also takes superscripts)
            break
        else:
            i += 1
    if i == end and s[end - 1:end] in ("/", "+", "=", "-", "−"):  # the next character decides
        i = end - 1
    while i > 0 and s[i - 1] in "√×÷" + SUPERS:  # (a superscript run at the end may go on: 10²³)
        i -= 1
    return i


def _group(s: str, i: int) -> tuple[str, int]:
    """The argument starting at ``s[i]``: a braced group, or one character / command."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth, j = 0, i
        while j < len(s):
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)
    m = re.match(r"\\[A-Za-z]+", s[i:])
    return (m.group(), i + m.end()) if m else (s[i], i + 1)


FACTOR = re.compile(r"\s*(?:[A-Za-z0-9(（π]|\\(?:[dt]?frac|sqrt|pi)(?![A-Za-z]))")  # a factor right after


def _fracs(s: str, lang: str) -> str:
    out, i, last = "", 0, -1  # last: where the previous fraction ended in ``out``
    while True:
        m = re.search(r"\\[dt]?frac(?![A-Za-z])", s[i:])
        if not m:
            return out + s[i:]
        out += s[i:i + m.start()]
        num, j = _group(s, i + m.end())
        den, j = _group(s, j)
        num, den = _speak(num, lang), _speak(den, lang)
        before = out.rstrip()[-1:]
        if out.rstrip().endswith("乘"):
            out = out.rstrip()  # the fraction before already put it
        elif function_end(out):
            pass  # \sin\frac{\pi}{6}: the argument of a function
        elif len(out.rstrip()) == last or before.isascii() and before.isalpha() or before in ("π", ")", "）", "}", "]"):
            out = out.rstrip() + "乘"  # \frac{1}{2}\frac{3}{4}, x\frac{1}{2}
        elif before in "0123456789" and before:  # 1\frac{1}{2} is a mixed number; 2\frac{d}{4} and x^2\frac{1}{2} are products
            head = out[:re.search(r"\d+\s*$", out).start()].rstrip()[-1:]  # what the whole number follows
            mixed = num.isdigit() and den.isdigit() and not (head and (head.isascii() and head.isalnum() or head in "^_.}π)）"))
            out = out.rstrip() + ("又" if mixed else "乘")
        factor = FACTOR.match(s, j)  # \frac{a+b}{2}h: the factor is outside the fraction
        if SIMPLE.match(num) and SIMPLE.match(den):
            out += _fraction(num, den, lang)
        else:  # compound parts keep their grouping, and so does the whole next to an operator, power or factor
            said = "除以".join(x if SIMPLE.match(x) else f"（{x}）" for x in (num, den))
            whole = re.search(r"(?:除以|乘|减|负)\s*$", out) or s[j:].lstrip().startswith("^") or factor
            out += f"（{said}）" if whole else said
        if factor:
            out += "乘"
        i, last = j, len(out)  # (``out`` ends with the fraction: no trailing space)


def _roots(s: str, lang: str) -> str:
    out, i = "", 0
    while True:
        m = re.search(r"\\sqrt(?![A-Za-z])\s*(?:\[([^\]]*)\])?", s[i:])
        if not m:
            return out + s[i:]
        out += s[i:i + m.start()]
        if m.group(1) and re.search(r"[0-9A-Za-z）)]\s*$", out) and not function_end(out):
            out = out.rstrip() + "乘"  # 2\sqrt[3]{8}: the coefficient stays apart from the index
        index = _speak(m.group(1) or "2", lang)
        arg, i = _group(s, i + m.end())
        arg = _speak(arg, lang)
        arg = arg if SIMPLE.match(arg) else f"（{arg}）"
        out += f"根号{arg}" if index == "2" else f"{index}次根号{arg}"
        if FACTOR.match(s, i):
            out += "乘"  # \sqrt{2}x: the factor is outside the root


SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def _brace_exponents(s: str) -> str:
    """``x^\\infty`` / ``x^\\frac{1}{2}``: the command (with its arguments) becomes one braced exponent
    before commands turn into words; superscript digits become ``^{...}``."""
    s = re.sub(r"[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^{" + m.group().translate(SUPERSCRIPT) + "}", s)
    out, i = "", 0
    while (k := s.find("^", i)) >= 0:
        j = k + 1
        while j < len(s) and s[j] == " ":
            j += 1
        m = re.match(r"\\([A-Za-z]+)", s[j:])
        if not m:
            out, i = out + s[i:k + 1], k + 1
            continue
        end = j + m.end()
        if m.group(1) == "sqrt" and (opt := re.match(r"\s*\[[^\]]*\]", s[end:])):
            end += opt.end()  # the root index
        args = {"frac": 2, "dfrac": 2, "tfrac": 2, "sqrt": 1, "text": 1, "mathrm": 1, "mathbf": 1, "mathit": 1,
                "operatorname": 1}
        for _ in range(args.get(m.group(1), 0)):
            end = _group(s, end)[1]
        out, i = out + s[i:k] + "^{" + s[j:end] + "}", end
    return out + s[i:]


def _powers(s: str, lang: str) -> str:
    out, i = "", 0
    while (k := s.find("^", i)) >= 0:
        exp, j = _group(s, k + 1)
        exp = _speak(exp, lang)
        if lang == "en":  # the exponent comes after "to the power of": a compound one keeps its grouping
            exp = exp if re.fullmatch(r"负?[A-Za-z0-9.π]+", exp) else f"（{exp}）"
        out += s[i:k] + {"2": "的平方", "3": "的立方"}.get(exp, f"的{exp}次方" if lang == "zh" else f"的次方{exp}")
        i = j
    return out + s[i:]


def _speak(latex: str, lang: str) -> str:
    """A formula read out in the internal (Chinese) words; for English only the word order of
    fractions and powers differs, and ``speak_latex`` then puts the words in English."""
    keep = re.findall(r"<\|[^<>]*?\|>", latex)  # a control-token spelling stays as is for the filter after this stage
    if keep:
        return "".join(_speak(part, lang) if k % 2 == 0 else part
                       for k, part in enumerate(re.split(r"(<\|[^<>]*?\|>)", latex)))
    s = latex.replace("\n", " ")
    for pattern, word in DEGREES:  # before powers: 90^\circ is an angle
        s = pattern.sub(word, s)
    s = OPERATOR_NAME.sub(lambda m: f"\\{m.group(1)} ", s)  # \\operatorname{sin} is \\sin (a function: signs, no "乘")
    s = LOG_BASE.sub(lambda m: f"以{m.group(1) or m.group(2)}为底的对数 ", s)
    s = _brace_exponents(s)
    s = TEXT_CMD.sub(r"\1", s).replace("\\{", "（").replace("\\}", "）")  # visible braces
    s = DROP.sub(" ", s)
    for ch, cmd in (("−", "-"), ("÷", "\\div "), ("×", "\\times "), ("·", "\\cdot "), ("≤", "\\le "), ("≥", "\\ge "),
                    ("≠", "\\ne "), ("≈", "\\approx ")):
        s = s.replace(ch, cmd)
    for cmd, word in WORDS:  # first: an operator word before a minus makes it a sign
        s = re.sub(r"\s*" + re.escape(cmd) + r"(?![A-Za-z])\s*", word, s)
    # integer over integer is a fraction (2 ÷ 5/12 -> "2除以12分之5", not "2除以5除以12"); other slashes divide
    s = re.sub(r"(\d+)\s*/\s*(\d+)", lambda m: _int_fraction(s, m, lang), s)
    s = re.sub(r"\s*/\s*", "除以", s)
    def sign(m: re.Match) -> str:  # after an operator, an opening bracket or an opening "|": a sign
        head = s[:m.start()]
        opens_abs = head.rstrip().endswith("|") and head.count("|") % 2 == 1
        return (("正", "负") if opens_abs or SIGN_AFTER.search(head) or function_end(head) else ("加", "减"))[m.group(1) == "-"]

    s = re.sub(r"\s*([+-])\s*", sign, s)
    s = _fracs(s, lang)
    s = _roots(s, lang)
    s = _powers(s, lang)
    s = re.sub(r"\s*\*\s*", "乘", s)
    s = re.sub(r"\s*=\s*", "等于", s)
    s = re.sub(r"\s*<(?!\|)\s*", "小于", s)  # <| and |> stay: the control filter after this stage sees them
    s = re.sub(r"\s*(?<!\|)>\s*", "大于", s)
    s = re.sub(r"\\([A-Za-z]+)", r" \1 ", s)  # an unknown command keeps its name (\\cos, \\log)
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = s.replace("(", "（").replace(")", "）")
    s = re.sub(r"\s*([（）])\s*", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _int_fraction(s: str, m: re.Match, lang: str) -> str:
    """``5/12`` read as "12分之5" when it stands alone: no operand, power, slash or percent next
    to it, spaces skipped, and not part of a number with thousands separators (``12/ 3/2``,
    ``2^ 2/4``, ``20/25\\%`` and ``1,000/2`` keep the plain division)."""
    head, tail = s[:m.start()].rstrip(), s[m.end():].lstrip()
    before, after = head[-1:], tail[:1]
    if before and before in "0123456789._^}{/" or before.isascii() and before.isalpha() or \
            after and (after in "0123456789._^/{%\\" or after.isascii() and after.isalpha()) or \
            re.search(r"\d,$", head) or re.match(r",\d", tail):
        return m.group(0)
    return _fraction(m.group(1), m.group(2), lang)


def _fraction(num: str, den: str, lang: str) -> str:
    """Simple parts around the "分之" mark, in the reading order of ``lang``."""
    return f"{den}分之{num}" if lang == "zh" else f"{num}分之{den}"


def speak_latex(latex: str, lang: str = "zh") -> str:
    """A formula read out in ``lang`` ("zh" / "en")."""
    return _speak(latex, lang) if lang == "zh" else english(_speak(latex, lang))


def _superscript(run: str, lang: str) -> str:
    exp = run.translate(SUPERSCRIPT).replace("+", "")
    if lang == "zh":
        exp = exp.replace("-", "负")
        return {"2": "的平方", "3": "的立方"}.get(exp, f"的{exp}次方")
    return {"2": "squared", "3": "cubed"}.get(exp, "to the power of " + exp.replace("-", "negative "))


def _spaced(m: re.Match, word: str) -> str:
    """An English word in place of the match, with a space on each side unless the neighbour is
    a space, a bracket or (after it) punctuation."""
    s, a, b = m.string, m.start(), m.end()
    before = " " if a and not s[a - 1].isspace() and s[a - 1] not in "(（" else ""
    after = " " if b < len(s) and not s[b].isspace() and s[b] not in ")）,.;:!?" else ""
    return before + word + after


def speak_plain(text: str, prev: str = "", lang: str = "zh") -> str:
    """Arithmetic between numbers outside LaTeX, in ``lang``; ``prev`` (the text released before,
    already said) is context for the boundaries only."""
    s, n, en = prev + text, len(prev), lang == "en"
    s = PLAIN_FRACTION.sub(lambda m: m.group() if m.start() < n or s[:m.start()].rstrip(" \t").endswith(("/", "^", "*", "√"))
                           else f"{m.group(1)} over {m.group(2)}" if en else f"{m.group(2)}分之{m.group(1)}", s)
    for pattern, words in PLAIN_OPS:
        def said(m: re.Match, words=words) -> str:
            if m.start() < n:
                return m.group()
            word = words[en] if words else _superscript(m.group(), lang)
            return _spaced(m, word) if en else word
        s = pattern.sub(said, s)
    return s[n:]


TAG_LIKE = re.compile(r"<[^<>\s]*>")
TAG_START = re.compile(r"<\S*$")  # what may still become a spelling at the end (nested too)


def _untagged(text: str, drop: re.Pattern | None) -> str:
    """``text`` without the registered tokens spelled out (``drop``), nested too and with ``*``
    or backticks inside (``SpokenText`` removes those first), and without a start of one at
    the end: what the control filter removes."""
    def one(m: re.Match) -> str:
        return "" if drop and drop.fullmatch(re.sub(r"[*`]", "", m.group())) else m.group()

    while (t := TAG_LIKE.sub(one, text)) != text:
        text = t
    return TAG_START.sub("", text)


def first_signal(text: str, drop: re.Pattern | None = None) -> str | None:
    """The language the first signal of ``text`` outside LaTeX shows: "zh" for a CJK character
    or CJK punctuation, "en" for two ASCII letters in a row (one letter is often a variable).
    Token spellings (``_untagged``) are not text."""
    text, i = _untagged(text, drop), 0
    while True:
        k = min((j for j in (text.find(o, i) for o in OPENERS) if j >= 0), default=len(text))
        if m := SIGNAL.search(text, i, k):
            return "zh" if m.group(1) else "en"
        close = text.find(OPENERS[text[k:k + 2]], k + 2) if k < len(text) else -1
        if close < 0:
            return None
        i = close + 2


def _word(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


SPACE = "\ue000"  # around an English formula's words: a space if words meet there once the text is final


class WordSpace:
    """The commit path's last stage (``dual.answer``): a run of ``SPACE`` becomes one space when
    the characters on both sides are ASCII letters or digits, and nothing otherwise, so a
    formula's words keep apart from a word heard next to them across Markdown and token
    spellings, which the stages before remove. A run at the end waits for its next character."""

    def __init__(self) -> None:
        self.held = ""  # a run at the end
        self.last = ""  # the last character released

    def push(self, text: str) -> str:
        s = self.held + text
        cut = len(s.rstrip(SPACE))
        s, self.held = s[:cut], s[cut:]
        s = re.sub(SPACE + "+", lambda m: " " if _word(s[m.start() - 1] if m.start() else self.last)
                   and _word(s[m.end()]) else "", s)
        self.last = s[-1:] or self.last
        return s

    def finish(self) -> str:
        self.held = ""
        return ""


class MathSpeech:
    """One answer's spoken math. Its language is that of the answer's own text (``first_signal``):
    everything is held until the first signal (an answer is words; one with none is read when
    it ends). If the stream ends or is sealed first, what it holds is read in Chinese and the
    language stays unknown. An English answer turns Chinese for good at its first Chinese
    character (OK，…), a Chinese one stays Chinese, and the part of a formula released with
    Chinese inside (\\text{米}) is read in Chinese. An English formula's words come between two
    ``SPACE`` marks (``WordSpace``)."""

    def __init__(self, hold_chars: int = 400, drop: re.Pattern | None = None) -> None:
        self.hold_chars = hold_chars
        self.drop = drop  # registered token spellings: removed from a formula before it is read out
        self.raw = ""  # received, not yet released
        self.opener = self.closer = ""  # the open LaTeX span's delimiters ("" outside)
        self.prev = ""  # the last raw characters released outside LaTeX (boundary context)
        self.lang: str | None = None  # "zh" / "en" once the answer's text shows it

    @property
    def tail(self) -> str:
        """Raw text received but not yet released (an open span with its opener)."""
        return self.opener + self.raw

    def push(self, text: str) -> str:
        self.raw += text
        return self._run(final=False)

    def finish(self) -> str:
        return self._run(final=True)

    def _plain(self, text: str) -> str:
        if self.lang == "en" and (m := ZH.search(text)):  # no pattern looks ahead at a Chinese character
            head = self._plain(text[:m.start()])
            self.lang = "zh"
            return head + self._plain(text[m.start():])
        said = speak_plain(text, self.prev, self.lang or "zh")
        self.prev = (self.prev + text)[-16:]
        return said

    def _run(self, final: bool) -> str:
        if self.lang is None:
            self.lang = first_signal(self.tail, self.drop)
            if self.lang is None and not final:
                return ""
        return self._read(final)

    def _read(self, final: bool) -> str:
        out, s = [], self.raw
        while s:
            if self.closer:
                k = s.find(self.closer)
                long = len(s) > self.hold_chars and not 0 <= k <= self.hold_chars
                if k < 0 and not final and not long:
                    break
                if long:  # released by length, at the same place whatever the pieces
                    body, s = s[:self.hold_chars + 1], s[self.hold_chars + 1:]
                    # keep a control spelling or a closer's backslash whole
                    cut = body.rindex("<") if "<" in body[-16:] else len(body) - body.endswith("\\")
                    body, s = body[:cut], body[cut:] + s
                else:
                    body, s = (s[:k], s[k + 2:]) if k >= 0 else (s, "")
                while self.drop and self.drop.search(body):  # until none is left (nested spellings)
                    body = self.drop.sub("", body)
                lang = "zh" if ZH.search(body) else self.lang or "zh"
                said = speak_latex(body, lang)
                out.append(SPACE + said + SPACE if said and lang == "en" else said)
                self.opener = self.closer = ""
                self.prev = ")"  # a formula ends like an operand
                continue
            k = min((i for i in (s.find(o) for o in OPENERS) if i >= 0), default=-1)
            plain = s if k < 0 else s[:k]
            plain = plain.replace("\\)", "").replace("\\]", "")  # the closer of a span released by length
            if k < 0 and not final:
                cut = tail_start(plain, self.prev)
                plain, s = plain[:cut], plain[cut:]
                out.append(self._plain(plain))
                break
            out.append(self._plain(plain))
            if k < 0:
                s = ""
                break
            self.opener, self.closer, s = s[k:k + 2], OPENERS[s[k:k + 2]], s[k + 2:]
        if final:  # an opener with nothing after it says nothing
            self.opener = self.closer = ""
        self.raw = s
        return re.sub(r" +([，。！？；：、])", r"\1", "".join(out)) if out else ""
