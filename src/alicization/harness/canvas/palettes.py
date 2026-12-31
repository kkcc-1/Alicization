"""The colours of the built-in page theme: palettes in categories, one of which a page is shown in.

The built-in stylesheet (``themes/default.css``) names no colour of its own; it reads them from CSS variables.
A palette is one set of values for those variables. The server puts the deployment's default palette into every
page it hands out (``<style data-alice-theme-vars>``, right after the stylesheet); the browser is sent this whole
registry once (``canvas.themes``) and can show any page in any palette by replacing that one block, without the
page being written again. The choice is two steps, a category and then a palette, and each palette carries a
rating (out of 5) of how well it suits pages of this kind.

A palette is written down as a paper colour, an ink, two accents and eight series colours (a ninth, tenth ...
colour of a source palette is left out). Everything else is worked out here, so that no palette can make a page
hard to read: text in an accent colour is that colour darkened until it has a contrast of at least 4.5 against
the paper and against white, and the label on a series colour is white or ink, whichever reads better.

Where the colours come from: the ``anime`` palettes are named after characters whose colours inspired them, and
were picked by eye; ``museum`` follows palettes of the MetBrewer collection (CC0), ``academic`` the journal
palettes that plotting libraries ship and the Okabe-Ito set, ``traditional`` East Asian mineral pigments and a
Morandi-like set. Only colour values are used: no artwork, no logo.
"""

from __future__ import annotations

import re
from typing import Any

DEFAULT = "anime/nilou"
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
TEXT_CONTRAST = 4.5

# (id, {lang: name}, rating, paper, ink, accent, second accent, eight series colours, soft tint or None)
_P = tuple[str, dict[str, str], float, str, str, str, str, tuple[str, ...], str | None]
CATEGORIES: list[tuple[str, dict[str, str], list[_P]]] = [
    ("anime", {"zh": "二次元", "en": "Anime", "ja": "アニメ"}, [
        ("nilou", {"zh": "妮露", "en": "Nilou", "ja": "ニィロウ"}, 5.0, "#F8F2EC", "#14365F", "#D64F38", "#76A2B9",
         ("#14365F", "#D64F38", "#76A2B9", "#E0A640", "#2E8B8B", "#B5668C", "#5C7FA8", "#C9A27E"), "#BFD9E5"),
        ("ganyu", {"zh": "甘雨", "en": "Ganyu", "ja": "甘雨"}, 4.8, "#F2E8E3", "#33395B", "#8E2D30", "#5D74A2",
         ("#33395B", "#8E2D30", "#5D74A2", "#C9A24B", "#7FA8C9", "#A8566A", "#4F8A8B", "#8B7BB5"), "#C4D8F2"),
        ("tighnari", {"zh": "提纳里", "en": "Tighnari", "ja": "ティナリ"}, 4.8, "#F7F4EA", "#243257", "#297245", "#95345F",
         ("#297245", "#018A9D", "#E7C736", "#95345F", "#243257", "#B1C44E", "#8D5729", "#EDB0AF"), None),
        ("xiao", {"zh": "魈", "en": "Xiao", "ja": "魈"}, 4.6, "#F2F5F4", "#333C42", "#316658", "#706690",
         ("#316658", "#A4799E", "#5EA69C", "#706690", "#C2CFA2", "#333C42", "#C9A86A", "#7FA3B5"), None),
        ("ayaka", {"zh": "神里绫华", "en": "Ayaka", "ja": "神里綾華"}, 4.6, "#F1EFEC", "#2F3861", "#47558E", "#822D4A",
         ("#47558E", "#AE6B81", "#6982B9", "#822D4A", "#9DB4D6", "#C9A57A", "#7A6FA8", "#5E9AA6"), "#BCCAE0"),
        ("kokomi", {"zh": "珊瑚宫心海", "en": "Kokomi", "ja": "珊瑚宮心海"}, 4.4, "#F7E2DB", "#2E2C69", "#46499C", "#D8A398",
         ("#2E2C69", "#D8A398", "#46499C", "#8E8DC8", "#E3B66B", "#5FA3B8", "#C06C84", "#7FB6A4"), None),
        ("nahida", {"zh": "纳西妲", "en": "Nahida", "ja": "ナヒーダ"}, 4.4, "#F4F5F2", "#2E2F23", "#658873", "#D2BFA5",
         ("#658873", "#C9A66B", "#B9C78D", "#8C6F56", "#7FA6A0", "#5B6E4A", "#D2BFA5", "#A3B8C8"), None),
        ("kirara", {"zh": "绮良良", "en": "Kirara", "ja": "綺良々"}, 4.2, "#FAF6EE", "#2B4858", "#355D73", "#69A94E",
         ("#355D73", "#EAC772", "#69A94E", "#8DC0C8", "#D98A5F", "#D5C7AC", "#7A6C9E", "#B5546A"), None),
    ]),
    ("museum", {"zh": "博物馆名画", "en": "Museum", "ja": "名画"}, [
        ("hiroshige", {"zh": "广重浮世绘", "en": "Hiroshige", "ja": "広重"}, 5.0, "#FAF7F2", "#1F2B3B", "#376795", "#E76254",
         ("#376795", "#E76254", "#72BCD5", "#F7AA58", "#528FAD", "#EF8A47", "#AADCE0", "#FFD06F"), None),
        ("hokusai", {"zh": "北斋青金", "en": "Hokusai", "ja": "北斎"}, 4.7, "#F6F4EC", "#16283F", "#1D4E89", "#C96A4B",
         ("#1D4E89", "#C96A4B", "#2E7D8A", "#E0B15C", "#62A8AC", "#8C6B4F", "#C4D7B2", "#3F5F4A"), None),
        ("egypt", {"zh": "埃及矿彩", "en": "Egypt", "ja": "エジプト"}, 4.6, "#FAF5EA", "#22303F", "#0F7BA2", "#DD5129",
         ("#DD5129", "#0F7BA2", "#43B284", "#FAB255", "#2B4C7E", "#8C564B", "#7BA23F", "#B07AA1"), None),
        ("derain", {"zh": "德兰柔彩", "en": "Derain", "ja": "ドラン"}, 4.4, "#F7F5F0", "#2B2E4A", "#5C66A8", "#6F9969",
         ("#5C66A8", "#EFC86E", "#6F9969", "#808FE1", "#97C684", "#454A74", "#AAB5D5", "#C98B6B"), None),
        ("vangogh", {"zh": "梵高星夜", "en": "Van Gogh", "ja": "ゴッホ"}, 4.2, "#F5F4EE", "#2C2D54", "#434475", "#4E8A6E",
         ("#2C2D54", "#E3B23C", "#6B6CA3", "#4E8A6E", "#969BC7", "#C7773C", "#434475", "#87A8D0"), None),
    ]),
    ("academic", {"zh": "学术顶刊", "en": "Journals", "ja": "学術誌"}, [
        ("nature_npg", {"zh": "Nature NPG", "en": "Nature NPG", "ja": "Nature NPG"}, 5.0, "#F7F7F5", "#1F2933", "#3C5488", "#E64B35",
         ("#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"), None),
        ("science_aaas", {"zh": "Science AAAS", "en": "Science AAAS", "ja": "Science AAAS"}, 4.7, "#F7F7F8", "#1E2130", "#3B4992", "#BB0021",
         ("#3B4992", "#EE0000", "#008B45", "#631879", "#008280", "#BB0021", "#5F559B", "#A20056"), None),
        ("okabe_ito", {"zh": "Okabe-Ito 色盲友好", "en": "Okabe-Ito", "ja": "Okabe-Ito"}, 4.6, "#F8F8F6", "#222222", "#0072B2", "#D55E00",
         ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#333333"), None),
        ("lancet", {"zh": "Lancet 柳叶刀", "en": "Lancet", "ja": "Lancet"}, 4.5, "#F6F8FA", "#16283A", "#00468B", "#AD002A",
         ("#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"), None),
    ]),
    ("traditional", {"zh": "东方传统色", "en": "Traditional", "ja": "伝統色"}, [
        ("shanshui", {"zh": "青绿山水", "en": "Shanshui", "ja": "青緑山水"}, 4.7, "#F4F6F8", "#2A3530", "#2B6A6C", "#A85B33",
         ("#2B6A6C", "#A85B33", "#5C7A89", "#C99A49", "#4A5D4E", "#8FA89B", "#7A8C5A", "#6E8FA3"), None),
        ("morandi", {"zh": "莫兰迪", "en": "Morandi", "ja": "モランディ"}, 4.6, "#F6F4F1", "#3A3F45", "#779EC5", "#C2817D",
         ("#779EC5", "#C2817D", "#84AB8E", "#E0AD80", "#9FA2C3", "#A89F91", "#6F8A8A", "#B59AB0"), None),
        ("cinnabar", {"zh": "朱砂", "en": "Cinnabar", "ja": "朱砂"}, 4.3, "#FAF6F0", "#2B2623", "#C83C23", "#3A6B7C",
         ("#C83C23", "#3A6B7C", "#D49D42", "#A85B33", "#7A716A", "#5E8A7A", "#8C2F1B", "#B8A07A"), None),
    ]),
]
SURFACE = "#FFFFFF"


# ------------------------------------------------------------------ colour arithmetic (sRGB, WCAG 2 contrast)
def _rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def _hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c))):02X}" for c in rgb)


def mix(a: str, b: str, t: float) -> str:
    """``a`` with ``t`` (0..1) of ``b`` mixed in."""
    x, y = _rgb(a), _rgb(b)
    return _hex(tuple(x[i] + (y[i] - x[i]) * t for i in range(3)))


def luminance(h: str) -> float:
    def lin(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in _rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def readable(colour: str, *grounds: str, need: float = TEXT_CONTRAST) -> str:
    """``colour``, darkened just enough to be read as text on every one of ``grounds``."""
    out, step = colour, 0
    while any(contrast(out, g) < need for g in grounds) and step < 40:
        step += 1
        out = mix(colour, "#000000", step * 0.025)
    return out


def palette_vars(p: _P) -> dict[str, str]:
    """The CSS variables of one palette (name without the two dashes -> value), in a fixed order."""
    _, _, _, paper, ink, accent, accent2, series, soft = p
    v = {
        "bg": paper, "surface": SURFACE, "ink": ink,
        "ink-muted": readable(mix(ink, paper, 0.38), paper, SURFACE),
        "border": mix(ink, paper, 0.84),
        "track": mix(ink, SURFACE, 0.92),
        "zebra": mix(ink, SURFACE, 0.97),
        "accent": accent, "accent-ink": readable(accent, paper, SURFACE),
        "accent-2": accent2, "accent-2-ink": readable(accent2, paper, SURFACE),
        "accent-soft": mix(soft, SURFACE, 0.45) if soft else mix(accent, SURFACE, 0.87),
    }
    for i, c in enumerate(series, 1):
        v[f"s{i}"] = c
    for i, c in enumerate(series, 1):
        v[f"s{i}-ink"] = "#FFFFFF" if contrast("#FFFFFF", c) >= contrast(ink, c) else ink
    return {k: x.upper() for k, x in v.items()}


def vars_css(v: dict[str, str]) -> str:
    return ":root{" + "".join(f"--{k}:{x};" for k, x in v.items()) + "}"


def find(ref: str | None) -> _P | None:
    """The palette ``"category/id"`` names, or None."""
    cat, _, pid = (ref or "").partition("/")
    for cid, _, presets in CATEGORIES:
        if cid == cat:
            return next((p for p in presets if p[0] == pid), None)
    return None


def palette_css(ref: str | None = None) -> str:
    """The ``:root{...}`` block of a palette (the default one when none is named). Raises for an unknown name."""
    p = find(ref or DEFAULT)
    if p is None:
        raise ValueError(f"unknown canvas palette {ref!r}: a palette is named category/id, such as {DEFAULT!r}")
    return vars_css(palette_vars(p))


def registry(default: str | None = None) -> dict[str, Any]:
    """What the browser is sent: every category with its palettes, best rated first, and which one pages come in."""
    cats = []
    for cid, cname, presets in CATEGORIES:
        rows = []
        for p in sorted(presets, key=lambda x: -x[2]):
            v = palette_vars(p)
            rows.append({"id": p[0], "ref": f"{cid}/{p[0]}", "name": dict(p[1]), "rating": p[2],
                         "dots": [v["ink"], v["accent"], v["accent-2"], v["s3"], v["s4"]], "vars": v})
        cats.append({"id": cid, "name": dict(cname), "palettes": rows})
    return {"default": default or DEFAULT, "categories": cats}


__all__ = ["CATEGORIES", "DEFAULT", "contrast", "find", "palette_css", "palette_vars", "readable", "registry", "vars_css"]
