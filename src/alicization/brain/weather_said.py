"""The place word of the user's own weather question (``controller.harness.weather.said_place``, V23-N 2026-11-19).

V22 acceptance uG03: 「帮我查一下新加（坡）明天的天气」 was heard as 「…新家明天的天气」. Replayed 16 times, the model
called ``get_weather`` with city 「新家」 11 times (the fallback search and its candidate then asked 「是新加坡吗？」)
and with no city at all 5 times - and the tool answered those for the default city: Tokyo's forecast, not a word
about why Tokyo. With the switch on, a call without a city looks at the user's own sentence: a word standing in the
place slot of the weather question is taken as the city the user said and goes the way a passed city goes (a table
city -> its forecast; anything else -> the fallback search and its candidate logic). No place word (「明天天气怎么样」
「今天外面冷吗」「明天出门要带伞吗」) -> ``None`` and the tool is exactly as before.

What counts as a place word, most certain first (``place_kind``):

* ``city``     a city of the forecast table in any supported writing (``weather_ext.normalize_city``)
* ``place``    a name of the place table, or one whose reading is close to / the beginning of one (``place_names``)
* ``unknown``  any other bare word in the slot (「苹果」「手机」): accepted only in a plain "<word> [time] 的天气 /
               气温" question (a weather NOUN: not 「…下雨吗」「…冷不冷」, where the word in front is as often
               「如果」 or 「窗外」 as a place) - no verb of going in front, no pronoun / particle / verb character
               inside

Pure functions; nothing here calls a model or the network.
"""

from __future__ import annotations

import re
import unicodedata

from alicization.brain import local_tools, place_names, weather_ext

_KANA = re.compile(r"[ぁ-ゖァ-ヺー]")
_HAN = re.compile(r"[㐀-䶿一-鿿]")
_NUM_ZH = "一二三四五六七八九十两兩廿"

# ------------------------------------------------------------------------------------------------- Chinese
WX_ZH = re.compile(r"天气|天氣|气温|氣溫|温度|溫度|下雨|下雪|降雨|降雪|降温|降溫|带伞|帶傘|冷不冷|热不热|熱不熱|冷吗|冷嗎|"
                   r"热吗|熱嗎|几度|幾度|多少度|预报|預報")
WX_NOUN_ZH = re.compile(r"天气|天氣|气温|氣溫|温度|溫度|预报|預報")
_TIME_ZH = (r"(?:大后天|大後天|后天|後天|明天|今天|昨天|今晚|明晚|今早|明早|今夜|现在|現在|目前|此刻|当前|當前|最近|近期|"
            r"今明两天|今明兩天|今明|这几天|這幾天|这两天|這兩天|近两天|近几天|未来几天|未來幾天|未来一周|未来三天|未来两天|"
            r"接下来几天|接下来|一会儿|一會兒|待会儿|等会儿|等下|"
            r"(?:这个?|這個?|本|下个?|下個?|上个?)(?:周|週|星期|礼拜|禮拜)(?:[一二三四五六日天末])?|"
            r"(?:周|週|星期|礼拜|禮拜)[一二三四五六日天末]|一周|一週|一个星期|"
            r"上午|下午|中午|晚上|早上|早晨|傍晚|夜里|夜裡|白天|凌晨|半夜|"
            rf"\d{{1,2}}月\d{{1,2}}[日号號]?|\d{{1,2}}[日号號]|[{_NUM_ZH}]+月[{_NUM_ZH}]+[日号號]?|[{_NUM_ZH}]+[号號]|"
            r"国庆节?|國慶節?|元旦|春节|春節|圣诞节?|聖誕節?|过年|過年|年底|月底|月初|年初|假期|长假)")
_LEAD_ZH = re.compile(
    r"^(?:那么|那麼|那|嗯+|啊|哦|哎|诶|欸|喂|对了|對了|还有|還有|然后|然後|顺便|順便|另外|再|"
    r"请问|請問|请|請|麻烦你|麻煩你|麻烦|麻煩|拜托|拜託|帮我|幫我|帮忙|幫忙|帮|幫|给我|給我|替我|"
    r"我想知道|我想问一下|我想问|我想問|我想|想知道|想问|想問|你知道|你觉得|你覺得|你看|你说|你說|你|我|"
    r"能不能|能否|可不可以|可以|告诉我|告訴我|跟我说说|说一下|說一下|说说|說說|讲讲|講講|"
    r"查一下|查查|查下|查询|查詢|搜一下|搜下|搜|查|看一下|看看|看下|看|问一下|问问|问下|問一下|问|問|了解一下|知道|"
    r"听说|聽說|据说|據說|好像|感觉|感覺|觉得|覺得|看起来|看起來|一下|"
    r"如果|要是|假如|万一|萬一|因为|因為|所以|但是|可是|不过|不過|而且|虽然|雖然|其实|其實|反正|到时候|到時候|那时候|"
    r"当时|當時|平时|平時|通常|一般|刚才|剛才|已经|已經|一直|正在|突然|也许|也許|估计|估計|希望|担心|擔心|怎么|怎麼|"
    r"为什么|為什麼|" + _TIME_ZH + r"|的)")
_TRAIL_ZH = re.compile(
    r"(?:的|会不会|會不會|会|會|要不要|用不用|该不该|需不需要|需要|要|是不是|有没有|有沒有|可能|大概|应该|應該|"
    r"到底|究竟|呢|吧|啊|呀|哦|最高|最低|平均|体感|體感|实时|實時|具体|具體|详细|詳細|大致|"
    r"那个地方|那個地方|这个地方|這個地方|那边|那邊|那里|那裡|那儿|那兒|这边|這邊|这里|這裡|这儿|這兒|当地|當地|附近|一带|一帶|"
    r"地区|地區|市内|市內|市区|市區|" + _TIME_ZH + r")$")
_EVENT_ZH = re.compile(r"(?:那天|当天|當天|那几天|那幾天|那两天|期间|期間|的时候|的時候|那会儿|那時候|时|時)$")
_MOVE_ZH = re.compile(r"^(?:要去|想去|打算去|准备去|準備去|飞往|飛往|飞去|飛去|去|到|在|回|来|來|飞|飛|从|從)")
# words that stand where a place could but are not one
STOP_ZH = frozenset(
    "这里 這裡 这边 這邊 这儿 這兒 那里 那裡 那边 那邊 那儿 那兒 哪里 哪裡 哪儿 哪边 外面 外边 外頭 外头 户外 戶外 室外 室内 室內 屋里 "
    "本地 当地 當地 附近 这附近 周边 周邊 家 家里 家裡 我家 你家 老家 公司 学校 學校 单位 單位 小区 楼下 樓下 宿舍 店里 "
    "山上 山里 海边 海邊 郊外 野外 乡下 鄉下 城里 城裡 市里 市裡 路上 外地 国外 國外 国内 國內 全国 全國 各地 "
    "窗外 门外 門外 屋外 楼外 城外 天上 街上 海上 郊区 郊區 市中心 乡村 村里 院子 阳台 陽台 房间 房間 办公室 辦公室 "
    "体感 最高 最低 平均 实时 當前 当前 具体 详细 整体 总体 大概 一般 正常 "
    "今天 明天 后天 现在 最近 早晚 昼夜 白天 夜间 夜間 早上 晚上".split())
ACTIVITY_ZH = re.compile(
    r"出门|出門|出去|出行|出差|出发|出發|出游|出遊|外出|上班|上学|上學|下班|放学|放學|回家|回去|回来|过去|過去|过来|"
    r"旅游|旅遊|旅行|爬山|登山|跑步|散步|遛狗|洗车|洗車|洗衣|晾衣|晒被|晒衣|晾晒|钓鱼|釣魚|露营|露營|野餐|野营|骑车|騎車|"
    r"骑行|騎行|开车|開車|自驾|自駕|打球|踢球|游泳|滑雪|赏花|賞花|赏樱|看樱花|看红叶|约会|約會|婚礼|婚禮|运动会|運動會|"
    r"比赛|比賽|演唱会|演唱會|音乐节|音樂節|通勤|郊游|郊遊|远足|遠足|徒步|搬家|航班|飞机|飛機|起飞|起飛|活动|活動|考试|考試|"
    r"面试|面試|生日|聚会|聚會|烧烤|燒烤|拍照|摄影|攝影|遛弯|逛街|购物|購物|穿|戴")
# characters a bare place name does not carry (pronouns, particles, common verbs): only checked for an ``unknown`` word
_FUNC_ZH = frozenset("我你他她它们們咱您的了吗嗎呢吧啊呀嘛是有没沒不很都也还還就才又再和跟与與或把被让讓给給对對从從向往比这這那哪"
                     "什么麼怎为為谁誰几幾多少要想能会會该該得去来來回到在穿带帶戴开開骑騎坐跑走玩洗晒晾爬逛买買吃喝睡打踢拍")

# ------------------------------------------------------------------------------------------------- Japanese
WX_JA = re.compile(r"天気|気温|予報|雨|雪|傘|晴れ|寒い|寒く|寒そう|寒かっ|暑い|暑く|暑そう|暑かっ|何度")
_NK = "(?![㐀-䶿一-鿿])"      # a time word of one kanji only when no kanji follows (今治, 朝霞 are places)
_TIME_JA = (r"(?:明後日|あさって|明日|あした|あす|今日|きょう|今夜|今晩|今朝|いま|今週末|来週末|今週|来週|再来週|週末|"
            rf"今度|この先|これから|最近|ここ数日|[月火水木金土日]曜日?|午前中?|午後|夕方|今{_NK}|次{_NK}|朝{_NK}|昼{_NK}|夜{_NK}|"
            r"\d{1,2}月\d{1,2}日|\d{1,2}日)")
_EDGE_JA = re.compile(r"^(?:ねえ|ねぇ|あのね|あの|えっと|えーと|すみません|ちょっと|それじゃ|じゃあ|じゃ|ところで|そういえば|あと|"
                      + _TIME_JA + r"|の|は|って|も|に|で|、)")
_TRAIL_JA = re.compile(r"(?:あたり|辺り|周辺|付近|のほう|の方|方面|" + _TIME_JA + r"|では|でも|だと|なら|って|の|は|も|に|で|が|を|、)$")
STOP_JA = frozenset(
    "ここ こっち こちら そこ そっち そちら あそこ あっち あちら どこ 外 そと 家 うち おうち 自宅 会社 学校 職場 地元 近く 近所 "
    "この辺 この辺り このあたり そのへん 現地 屋外 屋内 室内 外出先 全国 各地 国内 海外 当日 その日 "
    "お出かけ おでかけ 外出 旅行 出張 通勤 通学 洗濯 散歩 ランニング 運動会 遠足 試合 花見 お花見 キャンプ ドライブ デート "
    "ゴルフ 釣り 登山 ハイキング イベント ライブ 最高 最低 平均 体感".split())

# ------------------------------------------------------------------------------------------------- English
WX_EN = re.compile(r"\b(?:weather|forecast|rain(?:ing|y)?|snow(?:ing|y)?|temperature|cold|hot|warm|chilly|sunny|humid|"
                   r"umbrella)\b", re.I)
_IN_EN = re.compile(r"\b(?:in|at|for|around|near)\s+((?:[A-Za-z][A-Za-z'.\-]*\s*){1,4})")
_HEAD_EN = re.compile(r"^(?:(?:what'?s|what is|how'?s|how is|check|tell me|show me|give me)\s+)?(?:the\s+)?"
                      r"((?:[A-Z][A-Za-z'.\-]*\s+){1,3})(?:weather|forecast)\b")
_TIME_EN = frozenset(
    "today tomorrow tonight now right this next weekend week month morning afternoon evening night noon later soon "
    "monday tuesday wednesday thursday friday saturday sunday on at over during for a an few couple days day hours "
    "hour minutes while moment time being currently tomorrow's today's tonight's weekend's".split())
STOP_EN = frozenset(
    "here there outside inside home town city area my our your the this that place neighborhood neighbourhood office "
    "work school general advance case fact case mind particular total it weather local current latest".split())


def _lang(text: str) -> str:
    if _KANA.search(text):
        return "ja"
    if _HAN.search(text):
        return "zh"
    return "en"


def place_kind(word: str, lang: str) -> str:
    """``city`` (forecast table) | ``place`` (place table, or a reading close to / starting one) | ``unknown``."""
    if local_tools.find_city(word) is not None or weather_ext.normalize_city(word) is not None:
        return "city"
    if place_names.in_table(word) or place_names.suggest(word, lang, prefix=True):
        return "place"
    return "unknown"


def _known(x: str) -> bool:
    """``x`` as it stands is a name of the forecast table or the place table: nothing more is peeled off it
    (那霸 starts with a word that is peeled off elsewhere, 京都 ends with one)."""
    return weather_ext._key(x) in weather_ext._ALIASES or place_names.in_table(x)


def _zh(clause: str) -> str | None:
    m = WX_ZH.search(clause)
    if m is None:
        return None
    x = clause[:m.start()]
    moved = event = False
    for _ in range(24):                       # one word off one end per step, never off a name that is already whole
        if _known(x):
            break
        y = x
        if _EVENT_ZH.search(x):
            event = True
            y = _EVENT_ZH.sub("", x, count=1)
        if y == x:
            y = _TRAIL_ZH.sub("", x, count=1)      # the end first: 「那霸后天的」 -> 那霸 before 那 is looked at
        if y == x:
            y = _LEAD_ZH.sub("", x, count=1)
        if y == x:
            mv = _MOVE_ZH.match(x)
            if mv and len(x) - mv.end() >= 2 and not moved:
                moved = True
                x = x[mv.end():]
                continue
            break
        x = y
    if event or not (2 <= len(x) <= 8) or x in STOP_ZH or ACTIVITY_ZH.search(x):
        return None
    if not re.fullmatch(r"[㐀-䶿一-鿿A-Za-z·・]+", x):
        return None
    if re.search(_TIME_ZH, x):
        return None
    kind = place_kind(x, "zh")
    if kind == "unknown" and (moved or WX_NOUN_ZH.fullmatch(m.group(0)) is None or any(ch in _FUNC_ZH for ch in x)):
        return None
    return x


def _ja(clause: str) -> str | None:
    m = WX_JA.search(clause)
    if m is None:
        return None
    x = clause[:m.start()]
    for _ in range(24):
        if _known(x):
            break
        y = _TRAIL_JA.sub("", x, count=1)
        if y == x:
            y = _EDGE_JA.sub("", x, count=1)
        if y == x:
            break
        x = y
    if not (2 <= len(x) <= 12) or x in STOP_JA:
        return None
    kind = place_kind(x, "ja")
    if kind == "unknown" and m.group(0) not in ("天気", "気温", "予報"):
        return None
    if kind == "unknown":
        # a bare noun only: all katakana, all kanji, or (3+) all hiragana; anything with particles / verbs is a phrase
        if not (re.fullmatch(r"[ァ-ヺー・]{2,}", x) or re.fullmatch(r"[㐀-䶿一-鿿々]{2,6}", x)
                or re.fullmatch(r"[ぁ-ゖー]{3,6}", x)):
            return None
        if re.fullmatch(r"[ぁ-ゖー]+", x) and re.search(r"(する|した|して|いく|ゆく|くる|なる|ない|たい|です|ます|だけ|から|まで|けど)$", x):
            return None
    elif not re.fullmatch(r"[㐀-䶿一-鿿々ぁ-ゖァ-ヺーA-Za-z・]+", x):
        return None
    return x


def _en(sentence: str) -> str | None:
    if WX_EN.search(sentence) is None:
        return None
    for m in list(_IN_EN.finditer(sentence)) + ([_HEAD_EN.match(sentence.strip())] if _HEAD_EN.match(sentence.strip()) else []):
        words = []
        for w in m.group(1).split():
            wl = w.casefold().strip(".'")
            if wl in _TIME_EN or (WX_EN.fullmatch(wl) is not None):
                break
            words.append(w.strip(".,"))
        if not words or words[0].casefold() in STOP_EN or all(w.casefold() in STOP_EN for w in words):
            continue
        x = " ".join(words)
        if not (3 <= len(x) <= 30):
            continue
        if place_kind(x, "en") == "unknown" and not words[0][:1].isupper():
            continue                              # 「rain in buckets」: an unknown word must at least look like a name
        return x
    return None


def said_place(user_text: str | None) -> str | None:
    """The word in the place slot of the user's weather question, or None. ``user_text``: what the user said since
    the last reply (a request split by pauses arrives joined with spaces); the last clause with a weather word is
    the one looked at."""
    text = unicodedata.normalize("NFKC", user_text or "").strip()
    if not text:
        return None
    lang = _lang(text)
    if lang == "en":
        for s in reversed([s for s in re.split(r"[.!?;\n]+", text) if s.strip()]):
            if WX_EN.search(s):
                return _en(s.strip())
        return None
    wx, fn = (WX_JA, _ja) if lang == "ja" else (WX_ZH, _zh)
    for c in reversed([c for c in re.split(r"[\s。．!?，,、；;…~]+", text) if c]):
        if wx.search(c):
            return fn(c)
    return None


def same_place(said: str, city: str) -> bool:
    """The model's ``city`` is the user's place word ``said``: the same writing, one inside the other, the same
    forecast-table city, the same row of the place table (纽约 / New York), the same reading (济宁 / 済寧), or the
    place ``said`` sounds like / begins (曼古 -> 曼谷, 旧金 -> 旧金山: the candidate logic agrees with the model)."""
    a, b = place_names.key(said), place_names.key(city)
    if not a or not b or a == b or a in b or b in a:
        return True
    ca = weather_ext.normalize_city(said) or local_tools.find_city(said)
    cb = weather_ext.normalize_city(city) or local_tools.find_city(city)
    if ca and cb:
        return ca == cb
    if place_names.mentions(city, said) or place_names.mentions(said, city):
        return True

    def names(p: dict) -> set[str]:
        return {place_names.key(n) for n in (*(p.get("zh_all") or [p.get("zh")]), p.get("ja"), p.get("en")) if n}

    if any(a in ns and b in ns for ns in map(names, place_names.places())):
        return True
    for lang in ("zh", "ja", "en"):
        for c in place_names.suggest(said, lang, prefix=True):
            if b in names(c) or (cb and cb in {weather_ext.normalize_city(n) for n in (c["zh"], c["ja"], c["en"]) if n}):
                return True
    return False
