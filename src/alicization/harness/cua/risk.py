"""Which actions need the user's yes: a deterministic gate in front of every action.

Classes: ``observe`` (waiting: nothing is touched), ``navigate`` (carried out without asking) and ``commit`` (asked
for each time, see ``runner.py``). Two more answers stop an action before any question: ``refused`` (typing into a
password field, or into a field whose own name asks for a password: never done, whoever asks) and ``rejected``
(an action kind this executor does not have, or an action aimed at a control that is disabled: it could not do
anything, so nobody is asked about it).

What an action touches is its *target set*: every enabled element whose box contains the point the action lands on,
plus the element it names. A harmless child (an icon, a label) inside a button that sends something is therefore
judged like the button. An action is ``commit`` when

* an element of the target set matches the commit words by name or role (send, pay, delete, install, submit,
  publish, sign out, format, allow, confirm, transfer and their Chinese and Japanese counterparts), or
* it is aimed at a point where no element is known (nothing can be said about it), or
* it presses Enter after typing, or types a line break (which is Enter to many fields), anywhere but in a search
  field or a browser's address bar. What counts is the innermost element where the keys land: it has to be a
  field by its role, and a search field or address bar by its role or name. Neither a window or group around it
  that is called "Search results", nor a larger element the action names, proves anything, and "Address" and
  "URL" by themselves prove nothing either: those are fields of forms. Or
* the model declared it so. The model's word can only tighten: it never lowers one of the rules above.

Limits, stated plainly. This is a word list, not understanding: it knows a control only by the name and role the
machine reports, it has never been measured on real screens, and a destructive control with an unlisted or missing
name passes as ``navigate`` when it sits inside a known element. Keyboard shortcuts, dragging and scrolling are not
in the action space, so nothing here judges them. Treat it as a first line, not as the safety of the system.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from alicization.harness.cua.actions import action_point, elements_at, find_element
from alicization.harness.cua.types import ACTION_KINDS, Action, Element

OBSERVE, NAVIGATE, COMMIT, REFUSED, REJECTED = "observe", "navigate", "commit", "refused", "rejected"

_COMMIT_LATIN = re.compile(
    r"\b(send|pay|payments?|purchase|buy|order|check ?out|delete|remove|erase|empty trash|install|uninstall|submit"
    r"|publish|post|sign ?out|log ?out|format|allow|confirm|transfer)\b", re.I)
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
_SEARCH_LATIN = re.compile(r"\b(search|find|address bar)\b", re.I)
_SEARCH_CJK = ("搜索", "搜寻", "搜尋", "查找", "地址栏", "網址列", "検索", "アドレスバー")
_FIELD_ROLE = re.compile(r"field|text ?(area|box)|textbox|searchbox|combo ?box|input|edit", re.I)
_SECRET_LATIN = re.compile(r"\b(password|passcode|passphrase)\b", re.I)
_SECRET_CJK = ("密码", "密碼", "口令", "パスワード", "暗証")
_JOINED = re.compile(r"[_\-\u2010-\u2015]+")        # send_button, Sign-out
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")         # sendButton


@dataclass(frozen=True)
class Verdict:
    """``cls`` is one of the five answers above. ``target`` is the element the action is named after, for the
    user and for telling a repeat: the element the action names, else the smallest one under its point; when
    that one has no name of its own (an icon), the control around it whose name or role matched a commit word.
    A refused action is named after the password field. ``targets`` is the whole target set."""

    cls: str
    reason: str = ""
    target: Element | None = None
    targets: tuple[Element, ...] = ()


def target_set(action: Action, elements: tuple[Element, ...]) -> list[Element]:
    """Every enabled element under the action's point, smallest first, led by the element the action names."""
    named = find_element(elements, action.element)
    under = elements_at(action_point(action, elements), elements)
    return ([named] if named is not None else []) + [e for e in under if e is not named]


def _words(el: Element) -> str:
    """Role and name as words: what is joined by "_" or "-" or by a capital letter is spelled apart."""
    return _CAMEL.sub(" ", _JOINED.sub(" ", f"{el.role} {el.name}"))


def _commit_word(el: Element) -> str | None:
    text = _words(el)
    m = _COMMIT_LATIN.search(text)
    if m:
        return m.group(0).lower()
    return next((w for w in _COMMIT_CJK if w in text), None)


def _is_search_field(el: Element) -> bool:
    """Something to type into, by its role, that its role or name calls a search field or an address bar."""
    text = _words(el)
    return (bool(_FIELD_ROLE.search(_CAMEL.sub(" ", _JOINED.sub(" ", el.role))))
            and (bool(_SEARCH_LATIN.search(text)) or any(w in text for w in _SEARCH_CJK)))


def _asks_for_a_secret(el: Element) -> bool:
    text = _words(el)
    return bool(_SECRET_LATIN.search(text)) or any(w in text for w in _SECRET_CJK)


def classify(action: Action, elements: tuple[Element, ...], declared: str = "normal") -> Verdict:
    if action.kind not in ACTION_KINDS:
        return Verdict(REJECTED, f"unknown action {action.kind!r}")
    if action.kind == "wait":
        return Verdict(OBSERVE)
    targets = tuple(target_set(action, elements))
    target = targets[0] if targets else None
    spot = elements_at(action_point(action, elements), elements, usable_only=False)
    field = spot[0] if spot else target              # where keys land: the innermost thing there, usable or not
    if action.kind == "type":
        secret = next((e for e in targets if e.secure), None)
        if secret is None and field is not None and _asks_for_a_secret(field):
            secret = field                           # a password field that does not say so, e.g. shown in clear
        if secret is not None:
            return Verdict(REFUSED, "typing into a password field is never done; the user has to type it",
                           secret, targets)
    aim = find_element(elements, action.element)     # what it is aimed at, usable or not
    if aim is None:
        aim = spot[0] if spot else None
    if aim is not None and not aim.enabled:
        return Verdict(REJECTED, "the control is disabled", aim, targets)
    for el in targets:
        word = _commit_word(el)
        if word:
            # An icon on "Send" is called "Send". A button with a name of its own keeps it, even inside a dialog
            # whose title has a commit word: "Cancel" in "Delete this file?" is asked about as "Cancel".
            named = target is not None and bool(target.name.strip())
            return Verdict(COMMIT, f"the target matches {word!r}", target if named else el, targets)
    if not targets:
        return Verdict(COMMIT, "no known element at this point", None, ())
    if action.kind == "type" and not (field is not None and _is_search_field(field)):
        if action.submit:
            return Verdict(COMMIT, "Enter is pressed outside a search or address field", target, targets)
        if any(c in (action.text or "") for c in "\r\n"):
            return Verdict(COMMIT, "the text has a line break, which is Enter to many fields", target, targets)
    if declared == "commit":
        return Verdict(COMMIT, "declared by the model", target, targets)
    return Verdict(NAVIGATE, "", target, targets)


__all__ = ["COMMIT", "NAVIGATE", "OBSERVE", "REFUSED", "REJECTED", "Verdict", "classify", "target_set"]
