"""Deterministic tools of the solver (harness/reason/solver.py): arithmetic and date / weekday / time arithmetic.

Nothing a model writes is ever executed. ``calc`` parses the expression with ``ast`` and evaluates a whitelist of
node types itself (numbers, + - * / // % **, unary + -, parentheses); names, attribute access, calls, subscripts,
comprehensions, strings and everything else are refused. Limits: 200 characters of input, nesting depth 12,
exponent at most 64 in absolute value, operands and results at most 10**30. ``date_calc`` takes fixed fields
(a date, a time, whole days / minutes to add, an end date) and uses ``datetime`` only.

Both return plain text for the solver (``"= 2580"``, ``"2026-11-24 (Tuesday)"``) or ``"error: ..."``; they never
raise.
"""

from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re
import unicodedata
from typing import Any

MAX_EXPR_CHARS = 200
MAX_DEPTH = 12
MAX_EXPONENT = 64
MAX_ABS = 10 ** 30
MAX_DAYS = 200 * 366          # +- about 200 years
MAX_MINUTES = 60 * 24 * 366

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
# what people and models write instead of Python operators
_SUBST = (("×", "*"), ("✕", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("＋", "+"), ("－", "-"), ("＊", "*"),
          ("／", "/"), ("（", "("), ("）", ")"), ("^", "**"))
_THOUSANDS = re.compile(r"(?<=\d)[,，](?=\d{3}(?!\d))")


class CalcError(ValueError):
    pass


def _check(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise CalcError("result is not a finite number")
    if abs(v) > MAX_ABS:
        raise CalcError("number too large")
    return v


def _eval(node: ast.AST, depth: int) -> Any:
    if depth > MAX_DEPTH:
        raise CalcError("expression nested too deeply")
    if isinstance(node, ast.Expression):
        return _eval(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CalcError("only numbers are allowed")
        return _check(v)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _check(_UNARY[type(node.op)](_eval(node.operand, depth + 1)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a = _eval(node.left, depth + 1)
        b = _eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(b) > MAX_EXPONENT:
                raise CalcError(f"exponent larger than {MAX_EXPONENT}")
            if a == 0 and b < 0:
                raise CalcError("division by zero")
            if abs(a) > 1 and abs(b) * math.log10(abs(a)) > 30:
                raise CalcError("number too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise CalcError("division by zero")
        v = _BIN[type(node.op)](a, b)
        if isinstance(v, complex):
            raise CalcError("result is not a real number")
        return _check(v)
    raise CalcError("only numbers, + - * / // % ** and parentheses are allowed")


def format_number(v: Any) -> str:
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        s = f"{v:.10g}"
        return s
    return str(v)


def calc(expression: Any) -> str:
    """``"(3800 * 0.8) - 500"`` -> ``"= 2540"``; anything outside the whitelist -> ``"error: ..."``."""
    if not isinstance(expression, (str, int, float)) or isinstance(expression, bool):
        return "error: the expression must be text"
    expr = str(expression).strip()
    if not expr:
        return "error: empty expression"
    if len(expr) > MAX_EXPR_CHARS:
        return f"error: expression longer than {MAX_EXPR_CHARS} characters"
    for a, b in _SUBST:
        expr = expr.replace(a, b)
    expr = unicodedata.normalize("NFKC", expr)
    expr = _THOUSANDS.sub("", expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "error: not an arithmetic expression"
    try:
        v = _eval(tree, 0)
    except CalcError as e:
        return f"error: {e}"
    except (OverflowError, ZeroDivisionError, RecursionError, MemoryError):
        return "error: cannot compute that"
    return "= " + format_number(v)


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_DATE = re.compile(r"^\s*(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})日?\s*$")
_TIME = re.compile(r"^\s*(\d{1,2})[:時](\d{1,2})分?\s*$")


def _parse_date(s: Any) -> dt.date:
    m = _DATE.match(str(s or ""))
    if not m:
        raise CalcError("date must be YYYY-MM-DD")
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError as e:
        raise CalcError(str(e)) from None


def _parse_time(s: Any) -> tuple[int, int]:
    m = _TIME.match(str(s or ""))
    if not m:
        raise CalcError("time must be HH:MM")
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        raise CalcError("time must be HH:MM (00:00-23:59)")
    return h, mi


def _int(v: Any, name: str, limit: int) -> int:
    if v is None or v == "":
        return 0
    if isinstance(v, bool):
        raise CalcError(f"{name} must be a whole number")
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, str) and re.fullmatch(r"\s*[-+]?\d{1,7}\s*", v):
        v = int(v)
    if not isinstance(v, int):
        raise CalcError(f"{name} must be a whole number")
    if abs(v) > limit:
        raise CalcError(f"{name} out of range")
    return v


def date_calc(date: Any = None, time: Any = None, add_days: Any = 0, add_minutes: Any = 0, until: Any = None) -> str:
    """Date / weekday / time arithmetic on fixed fields.

    * ``date`` (YYYY-MM-DD) [+ ``add_days``]: the resulting date and its weekday;
    * ``date`` + ``until``: the number of days from ``date`` to ``until`` (and both weekdays);
    * ``time`` (HH:MM) + ``add_minutes`` (with or without a ``date``): the resulting time (and the date when the time
      crosses midnight and a date was given; else how many days later)."""
    try:
        days = _int(add_days, "add_days", MAX_DAYS)
        minutes = _int(add_minutes, "add_minutes", MAX_MINUTES)
        d0 = _parse_date(date) if date not in (None, "") else None
        if until not in (None, ""):
            if d0 is None:
                raise CalcError("until needs a date")
            d1 = _parse_date(until)
            n = (d1 - d0).days
            return (f"{n} days from {d0.isoformat()} ({WEEKDAYS[d0.weekday()]}) to {d1.isoformat()} "
                    f"({WEEKDAYS[d1.weekday()]})")
        if time not in (None, ""):
            h, mi = _parse_time(time)
            base = dt.datetime.combine(d0 or dt.date(2000, 1, 1), dt.time(h, mi))
            t1 = base + dt.timedelta(days=days, minutes=minutes)
            if d0 is not None:
                return f"{t1.date().isoformat()} ({WEEKDAYS[t1.weekday()]}) {t1:%H:%M}"
            later = (t1.date() - base.date()).days
            return f"{t1:%H:%M}" + (f" ({later} day(s) later)" if later else "")
        if d0 is None:
            raise CalcError("give a date (YYYY-MM-DD) or a time (HH:MM)")
        d1 = d0 + dt.timedelta(days=days)
        if days:
            return f"{d1.isoformat()} ({WEEKDAYS[d1.weekday()]}); {d0.isoformat()} is a {WEEKDAYS[d0.weekday()]}"
        return f"{d1.isoformat()} ({WEEKDAYS[d1.weekday()]})"
    except CalcError as e:
        return f"error: {e}"
    except (OverflowError, ValueError) as e:
        return f"error: {e}"[:120]


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "calc",
        "description": "Evaluate an arithmetic expression exactly: numbers, + - * / // % ** and parentheses only "
                       "(e.g. 3800*0.8-500, 36*1000/3600).",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "date_calc",
        "description": "Date, weekday and time arithmetic. date (YYYY-MM-DD) + add_days -> the date and its weekday; "
                       "date + until -> days between; time (HH:MM) + add_minutes -> the clock time.",
        "parameters": {"type": "object", "properties": {
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "add_days": {"type": "integer"},
            "until": {"type": "string", "description": "YYYY-MM-DD"},
            "time": {"type": "string", "description": "HH:MM"},
            "add_minutes": {"type": "integer"}}}}},
]


# Lunar-calendar holidays (reason.date_rules: the ``holiday_date`` tool). Gregorian dates from the official calendars.
LUNAR_NEW_YEAR = {2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22", 2024: "2024-02-10",
                  2025: "2025-01-29", 2026: "2026-02-17", 2027: "2027-02-06", 2028: "2028-01-26", 2029: "2029-02-13",
                  2030: "2030-02-03", 2031: "2031-01-23", 2032: "2032-02-11", 2033: "2033-01-31", 2034: "2034-02-19",
                  2035: "2035-02-08"}
MID_AUTUMN = {2024: "2024-09-17", 2025: "2025-10-06", 2026: "2026-09-25", 2027: "2027-09-15", 2028: "2028-10-03",
              2029: "2029-09-22", 2030: "2030-09-12"}
DRAGON_BOAT = {2024: "2024-06-10", 2025: "2025-05-31", 2026: "2026-06-19", 2027: "2027-06-09", 2028: "2028-05-28",
               2029: "2029-06-16", 2030: "2030-06-05"}
HOLIDAYS = {"lunar_new_year": LUNAR_NEW_YEAR, "mid_autumn": MID_AUTUMN, "dragon_boat": DRAGON_BOAT}
HOLIDAY_ALIASES = {"lunar_new_year": ("lunar_new_year", "chinese_new_year", "spring_festival", "春节", "春節", "旧正月",
                                      "農暦新年", "农历新年", "过年"),
                   "lantern": ("lantern", "lantern_festival", "元宵", "元宵节", "元宵節"),
                   "mid_autumn": ("mid_autumn", "mid-autumn", "mooncake", "中秋", "中秋节", "中秋節"),
                   "dragon_boat": ("dragon_boat", "duanwu", "端午", "端午节", "端午節")}


def holiday_date(name: Any = None, year: Any = None) -> str:
    """The Gregorian date of a lunar-calendar holiday in ``year``: ``"2027-02-06 (Saturday)"`` or ``"error: ..."``."""
    key = str(name or "").strip().lower().replace(" ", "_")
    canon = next((k for k, al in HOLIDAY_ALIASES.items() if key in al), None)
    if canon is None:
        return "error: unknown holiday (lunar_new_year, lantern, mid_autumn, dragon_boat)"
    try:
        y = _int(year, "year", 3000)
    except CalcError as e:
        return f"error: {e}"
    table = HOLIDAYS["lunar_new_year" if canon == "lantern" else canon]
    if y not in table:
        return f"error: no table entry for {y} (have {min(table)}-{max(table)})"
    d = dt.date.fromisoformat(table[y])
    if canon == "lantern":
        d = d + dt.timedelta(days=14)
    return f"{d.isoformat()} ({WEEKDAYS[d.weekday()]})"


HOLIDAY_SCHEMA: dict[str, Any] = {"type": "function", "function": {
    "name": "holiday_date",
    "description": "Gregorian date of a lunar-calendar holiday in a year: lunar_new_year (Chinese New Year / 春节 / "
                   "旧正月), lantern (元宵), mid_autumn (中秋), dragon_boat (端午).",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "enum": ["lunar_new_year", "lantern", "mid_autumn", "dragon_boat"]},
        "year": {"type": "integer"}}, "required": ["name", "year"]}}}


def run_tool(name: str, args: Any) -> str:
    """One solver tool call -> its text result (``error: ...`` for anything wrong). Never raises."""
    if not isinstance(args, dict):
        return "error: arguments must be a JSON object"
    if name == "calc":
        return calc(args.get("expression"))
    if name == "date_calc":
        known = {"date", "time", "add_days", "add_minutes", "until"}
        if set(args) - known:
            return f"error: unknown arguments {sorted(set(args) - known)}"
        return date_calc(**{k: args.get(k) for k in known})
    if name == "holiday_date":
        return holiday_date(args.get("name"), args.get("year"))
    return f"error: unknown tool {str(name)[:40]!r}"
