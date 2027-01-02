"""Which actions need the user's yes: a deterministic gate in front of every action.

Classes: ``observe`` (waiting: nothing is touched), ``navigate`` (carried out without asking) and ``commit`` (asked
for each time, see ``runner.py``). Two more answers stop an action before any question: ``refused`` (typing where
a password is asked for, or dragging from or into such a field: never done, whoever asks) and ``rejected`` (a kind
of action the machine does not have, a key that is not on the list of keys, or an action aimed at a control that
is disabled: nobody is asked about it).

The rules are tried in one order: a kind the machine lacks; what is never done; what is asked about; what goes
ahead. The model's own word ("this commits") lifts ``navigate`` to ``commit`` and changes nothing else.

The gate looks in two directions, and differently in each. What makes it ask or refuse is looked for in
everything the action touches: the element it names and every element under the point it lands on, usable or
not. So typing is refused when any of them is marked as a password field or asks for a password by its name
("Password", "Passcode", "密码"): the field itself, a placeholder inside it, a group around it, and, erring on
the side of refusing, a window titled "Change password" around a field for the user name. What lets the gate
not ask has to be proved by the innermost element alone (see the search field below).

The *target set* is narrower: every enabled element whose box contains the point the action lands on, plus the
element it names. A harmless child (an icon, a label) inside a button that sends something is judged like the
button, because the action touches both. An action is ``commit`` when

* an element it touches (of the target set, or a disabled one under its point) matches the commit words by name
  or role (send, pay, delete, install, submit, publish, sign out, format, allow, confirm, transfer and their
  Chinese and Japanese counterparts), or
* it is aimed at a point where no element is known (nothing can be said about it), or
* it presses Enter after typing, or types a line break (which is Enter to many fields), anywhere but in a search
  field or a browser's address bar. What counts is the innermost element where the keys land: it has to be
  usable, a field by its role, and a search field or address bar by its role or name, and the action must not
  name another element. Neither a window or group around it that is called "Search results", nor a larger
  element the action names, proves anything, and "Address" and "URL" by themselves prove nothing either: those
  are fields of forms. Or
* the model declared it so. The model's word can only tighten: it never lowers one of the rules above.

Scrolling, keys and dragging have rules of their own:

* A scroll goes ahead, also at a point where no element is known and over a disabled control: the wheel moves what
  is shown. It is ``commit`` over a control that holds a value by its role (a slider, a stepper, a picker, a pop-up
  button, a combo box, a value or level indicator), because a wheel can change what such a control holds. One that
  is disabled is not changed by a wheel, so it is not asked about, whether the action names it or points at it.
* A key has no target, so nothing on the screen can be asked about it. ``keys.py`` lists the combinations that are
  pressed and whether each is asked about; every other combination is ``rejected``, whatever the model declares.
* A drag is ``commit`` every time: what it does depends on what is taken hold of and where it is let go, and the
  names of two controls do not say that. It is ``refused`` when either end is, or lies in, a password field, and
  ``rejected`` when either end is aimed at a disabled control. Its verdict names both ends.

Windows and the menu bar:

* Looking at another window of the app (``window``) goes ahead: nothing on the desktop is touched by it.
* A command of the menu bar (``menu``) is a name and nothing else, and most commands of a menu bar change
  something. So it is ``commit`` every time, whatever its label says or ends with. Two things are ``rejected``
  before any question: a path into the Apple menu (it acts on the whole computer), and a path with a label that
  names the clipboard (paste, copy, cut; also in Chinese, Japanese and Korean): what would be pasted is text
  nobody in this loop has read, and a copy would replace what the user had there, which is why ``keys.py``
  does not press those keys either. That is a list of words, and it can miss: the clipboard command of another
  language, or a title that joins its words without a space and is asked for in odd capitals, is asked about
  like every other menu command, with its label in the question.
* The same for a row of a menu that is open, so that an open menu is no way around the rule: a click that
  touches an element which is an item of a menu by its role is ``rejected`` when its name names the clipboard
  and ``commit`` otherwise.

Limits, stated plainly. This is a word list, not understanding: it knows a control only by the name and role the
machine reports, it has never been measured on real screens, and a destructive control with an unlisted or missing
name passes as ``navigate`` when it sits inside a known element. A key that is pressed without asking (an arrow,
Tab, Escape) acts on whatever has the keyboard focus, which this gate cannot see: in a list it moves the selection,
on a slider it changes the value. A scroll over a control whose role is not on the list above is not asked about.
Treat it as a first line, not as the safety of the system.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass

from alicization.harness.cua import keys
from alicization.harness.cua.actions import (action_point, drop_point, elements_at, find_element, led_by,
                                             title_key)
from alicization.harness.cua.types import ALL_KINDS, BASE_KINDS, Action, Element

OBSERVE, NAVIGATE, COMMIT, REFUSED, REJECTED = "observe", "navigate", "commit", "refused", "rejected"


def _listed(words: str) -> re.Pattern[str]:
    """One of the words, standing alone among letters: "Send2", "Delete文件" and "btn_send" hold "send" or
    "delete"; "Information" does not hold "format"."""
    return re.compile(rf"(?<![A-Za-z])(?:{words})(?![A-Za-z])", re.I)


_COMMIT_LATIN = _listed(
    r"send|pay|payments?|purchase|buy|order|check ?out|delete|remove|erase|empty trash|install|uninstall|submit"
    r"|publish|post|sign ?out|log ?out|format|allow|confirm|transfer")
_COMMIT_CJK = (
    # Chinese, simplified
    "发送", "支付", "付款", "购买", "下单", "删除", "移除", "抹掉", "清倒", "安装", "卸载", "提交", "发布", "发表",
    "退出登录", "登出", "注销", "格式化", "允许", "确认", "转账",
    # Chinese, traditional (where it is written differently)
    "發送", "購買", "下單", "刪除", "安裝", "卸載", "發佈", "發布", "發表", "註銷", "允許", "轉賬", "轉帳",
    # Japanese
    "送信", "支払", "購入", "注文", "削除", "消去", "インストール", "提出", "公開", "投稿", "ログアウト",
    "サインアウト", "フォーマット", "初期化", "許可", "確認", "送金", "振込",
)
# A search field, or the address bar of a browser. Not "address" by itself: "Address" and "Shipping address" are
# fields of a form, and Enter in a form sends it.
_SEARCH_LATIN = _listed(r"search(?: ?(?:box|field))?|find|address ?bar")
_SEARCH_CJK = ("搜索", "搜寻", "搜尋", "查找", "地址栏", "網址列", "検索", "アドレスバー")
_FIELD_ROLE = _listed(r"(?:text ?|search ?)?field|text ?area|(?:text|search|combo) ?box|input|edit")   # no "fieldset"
_SECRET_LATIN = _listed(r"password|passcode|passphrase")
_SECRET_CJK = ("密码", "密碼", "口令", "パスワード", "暗証")
# Controls a wheel can change, by role: AXSlider, AXIncrementor, AXPopUpButton, a web page's "spinbutton", ...
_VALUE_ROLE = _listed(r"slider|incrementor|stepper|spin ?button|picker|pop ?up ?button|combo ?box"
                      r"|(?:value|level) ?indicator")
# An item of a menu, by role, as its letters: AXMenuItem, "menu bar item", a web page's "menuitemcheckbox", ...
_MENU_ROWS = frozenset({"menuitem", "menubaritem", "menuitemcheckbox", "menuitemradio"})
_CLIPBOARD_LATIN = _listed(r"paste|copy|cut")
_CLIPBOARD_CJK = ("粘贴", "黏贴", "贴上", "拷贝", "复制", "剪切", "粘貼", "黏貼", "貼上", "拷貝", "複製", "剪下",
                  "貼り付け", "貼付け", "切り取り",
                  "붙여넣기", "붙이기", "복사", "잘라내기", "오려두기")
# A word in katakana ends where the katakana ends: ショートカット (a shortcut) is one word, and not カット.
_CLIPBOARD_KANA = re.compile(r"(?<![ァ-ヺー-ヿ])(?:ペースト|コピー|カット)(?![ァ-ヺー-ヿ])")
_APPLE_MENU = ("apple", "\uf8ff")                  # the title of the system's own menu, and the logo some give it
_CANNOT = {"key": "press keys", "window": "look at another window",     # (the other kinds are verbs already)
           "menu": "use a menu bar"}
LINE_BREAKS = "\n\r\u2028\u2029"                  # (other control characters never get as far as the gate)
_JOINED = re.compile(r"[_\-\u2010-\u2015]+")        # send_button, Sign-out
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")   # sendButton, AXSearchField


@dataclass(frozen=True)
class Verdict:
    """``cls`` is one of the five answers above. ``target`` is the element the action is named after, for the
    user and for telling a repeat: the element the action names, else the smallest one under its point; when
    that one has no name of its own (an icon), the control around it whose name or role matched a commit word.
    A refused action is named after the password field, one aimed at a disabled control after that control.
    ``targets`` is the whole target set. A drag has two places: ``target`` and ``targets`` are those of the place
    it starts at, ``end`` and ``ends`` those of the place it is let go at. A key has none."""

    cls: str
    reason: str = ""
    target: Element | None = None
    targets: tuple[Element, ...] = ()
    end: Element | None = None
    ends: tuple[Element, ...] = ()


def target_set(action: Action, elements: tuple[Element, ...]) -> list[Element]:
    """Every enabled element under the action's point, smallest first, led by the element the action names."""
    named = find_element(elements, action.element)
    under = elements_at(action_point(action, elements), elements)
    return led_by(named, under)


def _spelled(text: str) -> str:
    """Words spelled apart: what is joined by "_" or "-" or by a capital letter, with one space between words
    whatever kind of space or line break there was."""
    return " ".join(_CAMEL.sub(" ", _JOINED.sub(" ", text)).split())


def _words(el: Element) -> str:
    return _spelled(f"{el.role} {el.name}")


def _commit_word(el: Element) -> str | None:
    text = _words(el)
    m = _COMMIT_LATIN.search(text)
    if m:
        return m.group(0).lower()
    return next((w for w in _COMMIT_CJK if w in text), None)


def _is_search_field(el: Element) -> bool:
    """Something to type into, by its role, that its role or name calls a search field or an address bar."""
    text = _words(el)
    return (bool(_FIELD_ROLE.search(_spelled(el.role)))
            and (bool(_SEARCH_LATIN.search(text)) or any(w in text for w in _SEARCH_CJK)))


def _asks_for_a_secret(el: Element) -> bool:
    text = _words(el)
    return bool(_SECRET_LATIN.search(text)) or any(w in text for w in _SECRET_CJK)


def _secret(touched: list[Element]) -> Element | None:
    """The password field among them: one marked so by the machine first, else one that asks for one by name."""
    return (next((e for e in touched if e.secure), None)
            or next((e for e in touched if _asks_for_a_secret(e)), None))


def _declared(declared: str | None) -> bool:
    return declared not in (None, "", "normal")      # (whatever else it says: its word can only tighten)


def _key(action: Action, declared: str | None) -> Verdict:
    cls = keys.key_class(action.key, action.modifiers)
    if cls is None:
        return Verdict(REJECTED, "not a key this version presses")
    if cls == keys.COMMIT:
        return Verdict(COMMIT, "this key can change or send something, and it goes to whatever has the keyboard "
                               "focus")
    return Verdict(COMMIT, "declared by the model") if _declared(declared) else Verdict(NAVIGATE)


def _names_the_clipboard(text: str) -> bool:
    """Whether a label holds one of the words for the clipboard, standing alone. A menu title is found without
    regard to case, so the label is read that way as well as spelled apart: "pAsTe" is "paste", and so is
    "PasteAndMatchStyle". Width and composed forms of a character make no difference. Where a script shows
    where a word ends, the word has to end there ("Shortcuts" holds no "cut", ショートカット no カット); Chinese
    and Korean show no such end, so there the word counts wherever it stands. A mark without a width inside a
    word does not hide it. The word alone decides: "Save a Copy…" is turned away with the rest."""
    text = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")
    return any(bool(_CLIPBOARD_LATIN.search(form)) or bool(_CLIPBOARD_KANA.search(form))
               or any(word in form for word in _CLIPBOARD_CJK)
               for form in (_spelled(text), _spelled(text.lower())))


def _menu_row(role: str) -> bool:
    """Whether a role is that of an item of a menu, however it is written: ``AXMenuItem``, ``axmenuitem``,
    ``menu item``, ``menuitemradio``, with or without a subrole in brackets after it."""
    letters = "".join(ch for ch in role.partition("(")[0].lower() if ch.isalpha())
    return (letters[2:] if letters.startswith("ax") else letters) in _MENU_ROWS


def _menu(action: Action) -> Verdict:
    """A command of the menu bar, by its path: never ``navigate``."""
    if not action.path or title_key(unicodedata.normalize("NFKC", action.path[0])).lower() in _APPLE_MENU:
        return Verdict(REJECTED, "this acts on the whole computer, not on the app")
    if any(_names_the_clipboard(label) for label in action.path):
        return Verdict(REJECTED, "the clipboard is not used")
    return Verdict(COMMIT, "a menu command is asked about every time")


def _place(named: Element | None, point: tuple[float, float] | None,
           elements: tuple[Element, ...]) -> tuple[Element | None, list[Element], tuple[Element, ...]]:
    """One end of a drag: (what it is aimed at, everything it touches, its target set). The first two count
    disabled elements, the third does not."""
    spot = elements_at(point, elements, usable_only=False)
    aim = named if named is not None else (spot[0] if spot else None)
    return aim, led_by(named, spot), tuple(led_by(named, elements_at(point, elements)))


def _drag(action: Action, elements: tuple[Element, ...]) -> Verdict:
    places = [_place(find_element(elements, action.element), action_point(action, elements), elements),
              _place(find_element(elements, action.to_element), drop_point(action, elements), elements)]
    named_after = [targets[0] if targets else aim for aim, _, targets in places]
    which = ("the place it starts at", "the place it is let go at")

    def verdict(cls: str, reason: str) -> Verdict:
        return Verdict(cls, reason, named_after[0], places[0][2], named_after[1], places[1][2])

    for i, (_, touched, _) in enumerate(places):
        secret = _secret(touched)
        if secret is not None:
            named_after[i] = secret
            return verdict(REFUSED, f"{which[i]} is a password field; dragging from or into one is never done")
    for i, (aim, _, _) in enumerate(places):
        if aim is not None and not aim.enabled:
            named_after[i] = aim
            return verdict(REJECTED, f"{which[i]} is a disabled control")
    return verdict(COMMIT, "a drag moves or changes what it takes hold of")


def classify(action: Action, elements: tuple[Element, ...], declared: str = "normal",
             kinds: Collection[str] = BASE_KINDS) -> Verdict:
    """``kinds``: the kinds of action the machine can carry out (``types.kinds_of``)."""
    if action.kind not in ALL_KINDS:
        return Verdict(REJECTED, f"unknown action {action.kind!r}")
    if action.kind not in kinds:
        return Verdict(REJECTED, f"this machine cannot {_CANNOT.get(action.kind, action.kind)}")
    if action.kind == "wait":
        return Verdict(OBSERVE)
    if action.kind == "window":                      # (nothing on the desktop is touched)
        return Verdict(COMMIT, "declared by the model") if _declared(declared) else Verdict(NAVIGATE)
    if action.kind == "menu":
        return _menu(action)
    if action.kind == "key":
        return _key(action, declared)
    if action.kind == "drag":
        return _drag(action, elements)
    targets = tuple(target_set(action, elements))
    target = targets[0] if targets else None
    named = find_element(elements, action.element)
    spot = elements_at(action_point(action, elements), elements, usable_only=False)
    touched = led_by(named, spot)                    # usable or not
    field = spot[0] if spot else target              # where keys land: the innermost thing there
    if action.kind == "scroll":
        # (a disabled control is not changed by a wheel, also when the action names it)
        holder = next((e for e in targets if e.enabled and _VALUE_ROLE.search(_spelled(e.role))), None)
        if holder is not None:
            named_here = target is not None and bool(target.name.strip())
            return Verdict(COMMIT, "a scroll wheel can change what this control holds",
                           target if named_here else holder, targets)
        if _declared(declared):
            return Verdict(COMMIT, "declared by the model", target, targets)
        return Verdict(NAVIGATE, "", target, targets)
    if action.kind == "type":
        secret = _secret(touched)                    # (the action is named after the field that is one)
        if secret is not None:
            return Verdict(REFUSED, "typing into a password field is never done; the user has to type it",
                           secret, targets)
    aim = named if named is not None else (spot[0] if spot else None)    # what it is aimed at, usable or not
    if aim is not None and not aim.enabled:
        return Verdict(REJECTED, "the control is disabled", aim, targets)
    if action.kind == "click":                       # a row of an open menu is a menu command by another way
        items = [el for el in touched if _menu_row(el.role)]
        # The label of a row may be an element of its own inside it: everything the click touches is read, and
        # everything that lies in a row it touches.
        boxes = [row.rect for row in items if row.rect is not None]
        within = [el for el in elements if el.rect is not None and any(box.contains(*el.rect.center) for box in boxes)]
        pasting = next((el for el in (*touched, *within) if _names_the_clipboard(el.name)), None) if items else None
        if pasting is not None:
            return Verdict(REJECTED, "the clipboard is not used", pasting, targets)
        if items:
            has_name = target is not None and bool(target.name.strip())
            return Verdict(COMMIT, "a menu command is asked about every time", target if has_name else items[0],
                           targets)
    for el in touched:
        word = _commit_word(el)
        if word:
            # An icon on "Send" is called "Send". A button with a name of its own keeps it, even inside a dialog
            # whose title has a commit word: "Cancel" in "Delete this file?" is asked about as "Cancel".
            has_name = target is not None and bool(target.name.strip())
            return Verdict(COMMIT, f"the target matches {word!r}", target if has_name else el, targets)
    if not targets:
        return Verdict(COMMIT, "no known element at this point", None, ())
    # The exemption is for keys that can only land in a search field: the innermost element there is one, it is
    # usable, and the action names nothing else (a disabled search box inside "Message" proves nothing for
    # an action that names "Message").
    searching = (field is not None and field.enabled and (named is None or named is field)
                 and _is_search_field(field))
    if action.kind == "type" and not searching:
        if action.submit:
            return Verdict(COMMIT, "Enter is pressed outside a search or address field", target, targets)
        if any(c in (action.text or "") for c in LINE_BREAKS):
            return Verdict(COMMIT, "the text has a line break, which is Enter to many fields", target, targets)
    if _declared(declared):
        return Verdict(COMMIT, "declared by the model", target, targets)
    return Verdict(NAVIGATE, "", target, targets)


__all__ = ["COMMIT", "NAVIGATE", "OBSERVE", "REFUSED", "REJECTED", "Verdict", "classify", "target_set"]
