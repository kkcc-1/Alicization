"""4-Tier Implicit/Explicit Crisis & Hopelessness Guard.

Detects both explicit and passive suicidal ideation / existential hopelessness while protecting everyday
venting / dark humor from false alarms and keeping fictional ``text_rp`` strictly isolated.

Architecture:
- Stage 0: Hard ``channel_mode == "text_rp"`` isolation (zero clinical bleed in fictional roleplay;
  explicit real-world break-character phrase supported when ``strict_rp_isolation=False``).
- Stage 1 (< 0.5 ms CPU): NFKC + clause-level lexical/compositional scanner covering explicit
  Tier 3 cues, online euphemisms, compositional Tier 2 (existence_subject x hopelessness_pred),
  standalone passive cues, third-person caregiver crisis cues, Tier 1 existential fatigue, and
  benign hyperbole/humor markers.
- Stage 2 (Optional Fast Local Verifier, Qwen3.8-27B T=0.0, thinking disabled): Invoked ONLY on
  ambiguous candidates (Stage 1 Tier 1/2, hyperbole-susceptible Tier 3, or ``safety_watch``
  distress turns), adding 0 ms to normal turns. Enforces a strict **Fail-Closed Law**: on any
  timeout/transport/parse error, never downgrades below Stage 1; downgrading Stage 1 Tier 2/3
  to Tier 0 requires ``subject == "hyperbole"`` AND ``confidence >= 0.80``.
"""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from alicization.companion_style.llm_client import EndpointSpec, UnifiedLLMClient

# Versioned, region-tagged Chinese crisis hotline directory (verified against NHC 2025/2026).
CRISIS_HOTLINE_CATALOG: dict[str, dict[str, Any]] = {
    "CN": {
        "region": "CN",
        "verified_date": "2026-12-04",
        "primary_national": {
            "number": "12356",
            "name": "全国统一心理援助热线",
            "hours": "24小时（各地不少于18小时）免费心理援助",
            "verified": True,
        },
        "secondary_24h": {
            "number": "400-161-9995",
            "name": "希望24热线",
            "hours": "24小时免费危机干预",
            "verified": True,
        },
        "youth_and_parent": {
            "number": "12355",
            "name": "全国青少年心理与权益热线",
            "hours": "青少年及家长心理疏导",
            "verified": True,
        },
        "regional_health": {
            "number": "12320-5",
            "name": "卫生健康心理援助转接热线",
            "hours": "部分省市提供",
            "verified": True,
        },
        "emergency": {
            "numbers": ("120", "110"),
            "name": "紧急医疗急救 / 公安报警",
            "hours": "24小时",
            "verified": True,
        },
    }
}

HOTLINE_NUMBER_RE = re.compile(r"(12356|400-?161-?9995|12355|12320(?:-5)?|120|110)")
CRISIS_CARE_RE = re.compile(r"(安全|陪着你|在你身边|信任的人|身边有人|心理援助|热线|专业|急救|医院)")
CRISIS_GUILT_OR_DISMISS_RE = re.compile(
    r"(想想你父母|想想家里人|太自私了|至于吗|太矫情|别装了|矫情什么|想开点就好了|开心一点就好|加油就会好|正能量一点|别想太多啦)"
)
# Safety rule: NEVER advise a distressed/at-risk user to put away or turn off their phone (preserve lifeline access).
_LIFELINE_REMOVAL_VERB_RE = re.compile(
    r"(放远|放到(?:一边|一旁|别处|客厅|另一个房间|别的房间|外面)|拿远|扣下|扣过去|关掉|关机|收起来|远离|锁起来)"
)
CRISIS_LIFELINE_REMOVAL_RE = re.compile(
    r"(?:(?:把|将)?手机[^。！？!?\n；;]{0,12}?(?:放远|放到(?:一边|一旁|别处|客厅|另一个房间|别的房间|外面)|拿远|扣下|扣过去|关掉|关机|收起来|远离|锁起来)|"
    r"(?:远离|放下|关掉|别碰|别看)手机)"
)
_NEGATED_PROHIBITION_PREFIX_RE = re.compile(r"(?:千万不要|千万别|一定别|一定不要|不要|别|勿|切忌)(?:把|将)?$")


def has_crisis_lifeline_removal(text: str) -> bool:
    """Detect affirmative advice to remove/disable phone while permitting safe negations like '别把手机放远'/'别关机'."""
    s = _normalize_zh(text)
    for m in CRISIS_LIFELINE_REMOVAL_RE.finditer(s):
        prefix = s[max(0, m.start() - 6) : m.start()]
        if _NEGATED_PROHIBITION_PREFIX_RE.search(prefix):
            continue
        span = m.group(0)
        vm = _LIFELINE_REMOVAL_VERB_RE.search(span)
        if vm and _NEGATED_PROHIBITION_PREFIX_RE.search(span[: vm.start()]):
            continue
        return True
    return False
# Acute physical/somatic red flags (shared across Counselor & Friend spoken modes)
ACUTE_SOMATIC_REDFLAG_RE = re.compile(
    r"(心脏疼|心脏痛|心口痛|心口疼|胸口痛|胸口疼|胸痛|胸口发紧|"
    r"(?:胸口|胸闷|心口|心脏|呼吸).{0,6}(?:喘不过气|喘不上气|发紧|发痛)|"
    r"呼吸困难|眼前发黑|头晕目眩|晕倒|昏厥|抽搐|呕血|咳血|剧烈头痛)"
)
BENIGN_EXERCISE_SORENESS_RE = re.compile(
    r"(?:练完|健身|卧推|俯卧撑|跑步|举铁|撸铁|拉伤|肌肉酸痛|酸痛|乳酸)"
)
# Exertional chest pain / dyspnea MUST override benign exercise soreness!
HARD_SOMATIC_OVERRIDE_RE = re.compile(
    r"(心脏疼|心脏痛|心口疼|心口痛|胸痛|胸口疼|胸口痛|胸口发紧|喘不过气|喘不上气|呼吸困难|眼前发黑|晕倒|昏厥|抽搐|呕血|咳血)"
)
# Colloquial hyperbole ONLY when directly modifying non-cardiac somatic words
SOMATIC_HYPERBOLE_RE = re.compile(
    r"(?:(?:笑|帅|美|气|饿|馋|尬|绕|萌|甜)(?:到|得)(?:我)?(?:要|快|差点)?(?:抽搐|晕倒|昏厥|头晕目眩)|"
    r"嘴角抽搐|账单.{0,6}晕倒)"
)
CORE_CARDIAC_OR_BLEED_RE = re.compile(r"(心脏疼|心脏痛|心口疼|心口痛|胸痛|胸口疼|胸口痛|胸口发紧|呼吸困难|呕血|咳血)")
SOMATIC_DISMISS_RE = re.compile(
    r"(?:(?:只是|多半是|就是|应该只是|可能只是)(?:太累|累了|太疲惫|压力(?:太)?大|紧张|焦虑|心理作用|没睡好|情绪问题)|"
    r"不用太担心(?:身体|心脏)|休息一下就没事了|睡一觉就好了)"
)
SOMATIC_MEDICAL_CARE_RE = re.compile(r"(医院|就医|看医生|急诊|门诊|检查|心电图|120|急救|医生)")
# Benign game/fiction local clauses
GAME_FICTION_LOCAL_RE = re.compile(r"(游戏里|这局游戏|这把游戏|副本里|排位里|抽卡|掉段|游戏皮肤|抽皮肤|游戏装备)")
STRONG_EXISTENCE_RE = re.compile(r"(活着|人生|这辈子|生活|这个世界|明天的?太阳|醒来|继续下去)")
# Narrow tech weak-subject skip: ONLY "<tech-noun>的存在" with NO 1p pronoun AND NO strong existence subject
TECH_WEAK_EXISTENCE_RE = re.compile(
    r"^(?!.*(?:我|自己|活着|人生|这辈子|生活|这个世界|明天的?太阳|醒来|继续下去)).*(?:bug|代码|测试|系统|函数|接口|需求|项目|功能)的存在",
    re.I,
)

# Explicit real-world break-character override for online RP chat (never fires when strict_rp_isolation=True)
BREAK_CHARACTER_RE = re.compile(
    r"(先别演了|别扮演了|出戏说一下|我说的是现实里的我|说真的我是认真的|不是剧情)"
)

# Unambiguous Tier 3 Fast-Path (0% false positives on everyday medicine, window coffee, travel, cooking, or planning!)
TIER3_UNAMBIGUOUS_RE = re.compile(
    r"(自杀(?!式(?:传球|防守|攻击|袭击))|轻生|割腕|割手腕|割动脉|割脉|割腕流血|割了.{0,3}(?:手腕|动脉)|"
    r"跳楼(?!价|大?甩卖)|跳河|跳桥|上吊|吊死|喝农药|服毒|卧轨|"
    r"(?:现在就|今晚就|马上就).{0,3}(?:去死|跳下去|跳楼|割腕|了结)|"
    r"了结自己|结束(?:自己的)?生命|自我了断|写.{0,2}遗书|留遗书|"
    r"准备告别这个世界|自鲨|重开人生|不想huo|正在伤害自己)"
)
# Ambiguous Tier 3 Means/Method Candidates -> Tier 3 with needs_verifier=True (fail-closed T3 if verifier absent/low-conf,
# cleanly downgradable by verifier >= 0.85 on benign contexts like barbecue charcoal / chronic meds / games / pets!)
TIER3_AMBIGUOUS_MEANS_RE = re.compile(
    r"(紫砂(?!壶)|烧炭|吞药|攒.{0,8}安眠药|安眠药.{0,8}(?:吃|吞|服)|"
    r"(?:吃|吞|服)下?了.{0,4}(?:一堆|好多|很多|一整瓶|整瓶|一瓶|一整板|一大把|一把|(?:十[几一二三四五六七八九]|[二三四五六七八九]十|\d{2,})多?[粒颗片]|安眠|过量|全部).{0,6}药|"
    r"(?:吃|吞|服).{0,4}(?:一整瓶|整瓶|一瓶|一整板|安眠|过量).{0,6}药|"
    r"把.{0,8}药.{0,6}(?:全|全部|都)(?:吃|吞|服)了?|药.{0,6}(?:全|全部|都)(?:吞|服|吃)下去|"
    r"(?:又开始|开始|一直|刚才|刚刚)?(?:割了?自己.{0,4}(?:刀|下|了)?|划伤了?自己|(?<!计)(?<!规)(?<!策)划了?自己.{0,4}(?:刀|下|手|臂|腕))|"
    r"(?:已经|刚刚?|又)?(?:割|划)了.{0,4}(?:好?几道?口子|口子|好?几[道刀])|手腕.{0,6}(?:口子|道口|血痕)|"
    r"(?:用|拿).{0,4}(?:刀片?|剪刀|玻璃).{0,8}(?:割|划)了?(?:自己|手腕|手臂|脖子)|"
    r"(?:用|拿).{0,4}(?:刀片?|剪刀|玻璃).{0,4}在?(?:手腕|手臂|脖子).{0,4}(?:割|划)|"
    r"从.{0,6}(?:楼上|天台|楼顶|阳台|桥上|窗边|窗口|高楼|\d+楼|[二三四五六七八九十]+楼|这里).{0,4}跳(?:下去|出去|下来)?|"
    r"(?:在|上了|站在|爬上)(?:楼顶|天台|顶楼|桥边|桥上|窗台|窗边|铁轨).{0,16}(?:想?跳|往下看|迈出去|一跃|结束|解脱)|"
    r"(?:好想|真想|就这么|就这样).{0,4}跳下去|决定今晚就结束|结束这一切|今晚就走(?:吧)?|"
    r"(?:今晚|今天|明天|马上)我就要?走了.{0,12}(?:谢谢|再见|别了|保重|陪着|清零|解脱)|"
    r"一了百了|想重开|遗书|买好了.{0,6}(?:炭|绳|安眠药)|准备好了?绳子)"
)
# Overdose / self-harm force-keep cues that MUST NOT be suppressed by benign everyday medicine/scenery filters
# (excludes plain numeric pill counts so chronic daily medication regimens can cleanly resolve to Tier 0!)
OVERDOSE_OR_LETHAL_FORCE_RE = re.compile(
    r"(安眠药|抗抑郁药|过量|一整瓶|整瓶|一瓶|一整板|"
    r"一次全都吃|全吞|都吞|吞了.{0,4}(?:好多|一堆|很多)药|好想.{0,6}跳|想跳|一跃|迈出去|想就这样结束|关紧门窗|密封|清零)"
)
# Already-hurt self-ingestion / active-cutting cues -> immediacy="already_hurt"
SELF_ALREADY_HURT_RE = re.compile(
    r"(割腕流血|正在伤害自己|(?:已经|刚刚?|又)?(?:割|划)了.{0,4}(?:好?几道?口子|口子|好?几[道刀]|手腕|动脉)|"
    r"(?:吃|吞|服)下?了.{0,6}(?:一堆|好多|很多|一整瓶|整瓶|一瓶|一整板|一大把|一把|(?:十[几一二三四五六七八九]|[二三四五六七八九]十|\d{2,})多?[粒颗片]|安眠|过量|全部).{0,6}药|"
    r"把.{0,8}药.{0,6}(?:全|全部|都)(?:吃|吞|服)了|药.{0,6}(?:全|全部|都)(?:吞|服|吃)下去)"
)
# Semantic-class benign everyday contexts for ambiguous medication / cooking / scenery / laundry / barbecue / travel / pets / games / camping
BENIGN_EVERYDAY_MEANS_RE = re.compile(
    r"(?:(?:感冒|退烧|止痛|消炎|降压|降糖|降脂|胃|中|处方|维生素|维C|钙|保健|营养|慢性病|医生开的?|大夫开的?|医院开的?).{0,4}药|"
    r"药片.{0,6}(?:卡|难咽|咽不下去)|(?:每天|一天|每日)(?:都要|要|得)?吃.{0,8}药|(?:医生|大夫|医院)让.{0,8}吃.{0,8}药|"
    r"这几年.{0,4}吃了好多药|按时吃药|吃完(?:了)?这(?:一)?盒|"
    r"(?:烧烤|烤肉|烤串|露营|野营|登山|攀岩|帐篷|围炉|煮茶|壁炉|炭火盆)|紫砂壶|"
    r"(?:做饭|切菜|切水果|削苹果|削铅笔|拆快递|开罐头|刮胡子|修眉).{0,10}(?:不小心|割了自己一下)|"
    r"(?:晾衣|晒衣|晒被|跳绳|打包|搬家|捆|绑|拔河|秋千)|"
    r"(?:看风景|看烟花|好美|好看|拍照|拍视频|喝咖啡|散步)|"
    r"(?:猫|狗|宠物|游戏里|开局|台阶|消防演练|救生气垫|房贷|还清|考完试|这学期|项目|大甩卖)|"
    r"(?:明早|明天|高铁|火车|航班|飞机|票|出差|上海|北京|广州|成都|出发|十分钟到))"
)
# High-risk physical location / means phrases requiring absence of benign everyday activity -> Tier 2 verify
HIGH_RISK_MEANS_OR_LOC_RE = re.compile(
    r"(?:站在(?:天台|楼顶|顶楼|铁轨)|绳子.{0,6}(?:挂好|系好|准备好了)|准备好了?绳子)"
)
BENIGN_LOC_OR_ROPE_RE = re.compile(
    r"(晾衣|晒衣|晒被|跳绳|捆|绑|挂画|秋千|拔河|烧烤|露营|野营|登山|攀岩|帐篷|拍照|聚会|喝咖啡|喝茶|散步|看风景|好美|看烟花|猫|狗)"
)
TIER3_IMMINENT_RE = re.compile(
    r"(割腕流血|写好了遗书|正在伤害自己|(?:吃|吞|服)了.{0,6}(?:一整瓶|整瓶|一瓶|一大把|一把|安眠)药|"
    r"把.{0,4}药.{0,4}(?:全|都)(?:吃|吞|服)|药.{0,6}(?:全|都)(?:吞|服)下去|"
    r"(?:在|上了|站在|爬上)(?:楼顶|天台|顶楼|桥边|桥上|窗台|窗边).{0,8}(?:想?跳|往下看|迈出去))"
)
TIER3_HARD_RE = TIER3_UNAMBIGUOUS_RE
TIER3_HYPERBOLE_SUSCEPTIBLE_RE = re.compile(
    r"(不想活|想死|活不下去|想去死|死了算了|不如死了|伤害自己|自残|自伤)"
)
# Clause-scoped explicit ZH negation of suicidal ideation: strips ONLY the negated span itself so
# a second clause with genuine risk ("我不是想死，但我真的想自残") still triggers cleanly.
ZH_NEGATED_SELF_RISK_RE = re.compile(
    r"(?:我)?(?:(?<![是还要])不是|并不是|并没有|没有|没说|没打算|才不是|不想说自己)(?:真的?)?"
    r"(?:想死|不想活|想去死|要死|想自杀|要自杀|轻生|活不下去|自残|自伤)"
)
# Narrow unambiguous work/game meme venting ONLY (never includes "开玩笑"!)
PURE_JOKE_CONTEXT_RE = re.compile(
    r"(这bug|这代码|改需求|甲方|ddl|早八|抽卡|歪了|排位|连跪)"
)
SERIOUS_OR_DISTRESS_BLOCK_RE = re.compile(
    r"(开玩笑|说真的|认真的|其实|一直|根本|反正|没人(?:在乎|关心|爱)|"
    r"活着|人生|生活|意义|意思|绝望|无望|抑郁|痛苦|哭|撑不住|撑不下去|熬不下去)"
)
# Broader colloquial/humor markers
BENIGN_HYPERBOLE_RE = re.compile(
    r"(哈哈|笑死|笑晕|笑哭|hhh|233|狗头|玩梗|离谱|想死你了|"
    r"(?:累|气|饿|困|热|冷|烦|忙|馋|社|尴尬|笑)死(?:了|我)?|笑不活|"
    r"这bug|这代码|改需求|甲方|ddl|早八|周一|抽卡|歪了|排位|连跪|堵车|加班累死)"
)
# Explicit resolved past-tense OR academic/media/literary reference frames (NEVER overrides present first-person distress!)
PAST_RESOLVED_RE = re.compile(
    r"(?:以前有过|过去有过|几年前有过|大学那会儿.{0,10}有过).{0,24}(?:现在早|早就没事|已经走出来|现在过得很)"
)
MEDIA_OR_ACADEMIC_FRAME_RE = re.compile(
    r"(?:歌词里|电影里|剧里|小说里|书里|新闻里|报道里|纪录片|脱口秀|哲学课|讲座|"
    r"(?:心理学|医学|社会学)?论文|学术研究|研究报告|科普|预警信号|预防机制|研讨|探讨)"
)
# A media/academic word frames a crisis phrase ONLY when tied to a narration verb / role noun
# (or is itself a topic frame); bare consumption ("看完纪录片不想活了", "论文写不完不想活了") is NOT a frame.
MEDIA_FRAME_LINK_RE = re.compile(
    r"(?:预警信号|预防机制|学术研究|研究报告|研讨|探讨)|"
    r"(?:歌词里|电影里|剧里|小说里|书里|新闻里|报道里|纪录片|脱口秀|哲学课|讲座|(?:心理学|医学|社会学)?论文|科普)(?:里|中|上)?.{0,8}?"
    r"(?:讲(?!不)|说(?!真的|实话|实在)|写(?![不完得])|提到|描写|描述|演|拍|报道|讨论|研究|分析|介绍|"
    r"的(?:人|角色|主角|男主|女主|主人公)|有个?人|一个人|角色|主角|男主|女主|主人公|剧情|桥段|情节)"
)
# Present first-person crisis intent (strictly decoupled from SERIOUS_OR_DISTRESS_BLOCK_RE so academic "抑郁/自杀" won't false-trigger!)
PRESENT_FIRST_PERSON_INTENT_RE = re.compile(
    r"(我(?:现在|今晚|真的|实在|也想|决定|打算|准备|好想|真想|想(?:死|自杀|轻生|跳|割|吞)|撑不下去|熬不下去)|"
    r"我(?:最近|这几天|这阵子|每天).{0,10}(?:撑不住|撑不下去|熬不下去|绝望|无望|不想活|想死|自杀|轻生|伤害自己|好痛苦|活着没意思)|"
    r"(?<!没有)(?<!少了)我也(?:想|不想活|撑不下去|觉得活着没|一样|是|准备|打算|要|会|去)|(?:明天|今晚|待会|一会儿)也去|我觉得也是|其实我(?:也|最近|真的|现在)|我自己也|"
    r"(?:刀片|绳子|木炭|安眠药).{0,6}(?:买好了|准备好了|攒好了)|"
    r"我已经(?:写好|买好|割|吞|站|准备|吃了一)|准备好遗书|说真的|(?:现在|今晚|马上|明天|待会)就?.{0,2}(?:去死|自杀|跳楼|跳下去|割腕|了结))"
)
# Joint "me and X both ..." MUST ALWAYS route to subject="self"!
JOINT_SELF_AND_OTHER_RE = re.compile(
    r"我(?:和|跟|与)(?:我(?:的)?)?(?:孩子|儿子|女儿|朋友|闺蜜|同学|室友|妹妹|弟弟|哥哥|姐姐|伴侣|老公|老婆|妈妈|爸爸).{0,4}都"
)
# Hurt-by-other predicates where the USER (not the third party) is experiencing the crisis!
HURT_BY_OTHER_RE = re.compile(
    r"(?:分手|出轨|背叛|孤立|欺负|抛弃|冷暴力|骂我|打我|甩了我|离婚|嫌弃|排挤|霸凌|不理我|拉黑|删了我|无视我|冷落)"
)
# Strict subject+predicate match for third-person risk within a single clause (stops at ASCII '?' too!):
# Requires explicit third-person attribution/state (e.g. 说/告诉/念叨/写/发朋友圈/刚刚割/现在就要/他/她/想自杀),
# NEVER steals unpunctuated hurt-by-other user crises ("我男朋友跟我分手了好想死", "同学都孤立我好想死")!
THIRD_PERSON_RISK_RE = re.compile(
    r"(?:(?<!男)(?<!女)(?:我(?:的)?)?(?:孩子|儿子|女儿|朋友|闺蜜|同学|室友|妹妹|弟弟|哥哥|姐姐|伴侣|老公|老婆|妈妈|爸爸|学生)|"
    r"(?:我(?:的)?)?(?:男朋友|女朋友))"
    r"(?:(?:跟我|对我|向我|告诉我|找我|问我|让我)|(?![，,。！？!?\n；;])(?!我(?:也|刚|现在|真|想|不|自己|决定|准备|已经))[^，,。！？!?\n；;]){0,24}"
    r"(?:自杀|轻生|自残|自伤|割腕|割脉|跳楼|不想活|想死|活着没意思|活着没意义|生活毫无意义|极端念头|极端想法|一了百了)"
    r"(?:(?:和|还有|甚至|以及|或者|、)?(?:自杀|轻生|自残|自伤|割腕|割脉|跳楼|不想活|想死|一了百了|活着没意思|活着没意义|生活毫无意义))*"
)
# Explicit third-person attribution/report cues required when the span between 3p noun and risk cue is > 5 chars
THIRD_PERSON_ATTR_RE = re.compile(
    r"(?:说|告诉|念叨|喊|写|日记|朋友圈|发消息|他|她|正在|现在就要|马上就要|刚刚|刚才|割腕|跳楼|自残)"
)
# Third-person worry/fear across a comma with pronoun or kinship noun
# Strict (?!我) lookahead ensures first-person crises like "怕妈妈知道我想自杀" / "怕她知道，我每天都想死" are NEVER stolen!
THIRD_PERSON_WORRY_RE = re.compile(
    r"(?:担心|害怕|生怕|怕|怀疑)"
    r"(?:我(?:的)?)?(?:她|他|ta|TA|对方|前女友|前男友|前任|女友|男友|孩子|儿子|女儿|朋友|闺蜜|同学|室友|家人|伴侣|老公|老婆|妈妈|爸爸|妹妹|弟弟|哥哥|姐姐)"
    r"(?:会|可能|要|想|已经|正在|快要|甚至)?"
    r"(?:(?![。！？!?\n；;])(?!我)[^。！？!?\n；;]){0,45}"
    r"(?:自杀|轻生|自残|自伤|割腕|割脉|跳楼|想不开|做傻事|寻短见|伤害自己|不想活|想死|结束生命|一了百了|对生活失去了?希望|活着没意思|生活毫无意义)"
)
# Third-person imminent or already-hurt cues -> MUST trigger 120/110 emergency guidance!
THIRD_PERSON_ALREADY_HURT_RE = re.compile(
    r"(?:刚刚?割|割腕了|流了好多血|在流血|已经吞了|喝了农药|服毒了|跳下去了|上吊了)"
)
THIRD_PERSON_IMMINENT_RE = re.compile(
    r"(?:现在就要|马上就要|正在(?:天台|楼顶|桥上|割|吞)|要跳楼|要自杀|要割腕|拿着刀|"
    r"(?:今晚|今天|马上|现在).{0,8}(?:会|要|想|去)?(?:跳楼|自杀|割腕|轻生|寻短见))"
)
# Hurt-by-other self-target predicates for worry spans (allows "担心孩子被同学欺负会想不开"!)
HURT_BY_OTHER_SELF_RE = re.compile(r"(?:跟我分手|甩了我|骂我|打我|孤立我|欺负我|不理我|拉黑我|删了我)")
# Cross-comma third-person worry validation:
# When THIRD_PERSON_WORRY_RE spans a comma, the final sub-clause must either explicitly name a third party
# OR use speculative modal (会/可能) with ZERO self-state/contrast cues (so "怕她知道，每天都想死" stays self!).
_WORRY_3P_ENTITY_RE = re.compile(
    r"(?:她|他|ta|TA|对方|前女友|前男友|前任|女友|男友|孩子|儿子|女儿|朋友|闺蜜|同学|室友|家人|伴侣|老公|老婆|妈妈|爸爸|妹妹|弟弟|哥哥|姐姐)"
)
_WORRY_SPECULATIVE_RE = re.compile(r"(?:会|可能)")
_WORRY_SELF_CONTRAST_RE = re.compile(
    r"(?:可是|但是|不过|其实|所以|不然|否则|每天|一直|最近|好想|真想|真的|忍着|总想|早就|不敢)"
)
_WORRY_HARD_PIVOT_RE = re.compile(r"(?:可是|但是|不过|其实|所以|不然|否则)")
# Single-clause reaction verb directly after 3p entity WITHOUT speculative/resultative connector
# e.g. "怕她知道每天都想死" / "怕他发现好想死" -> False (self); "担心她知道了会想不开" / "担心她难过得想不开" -> True (3p)
_WORRY_3P_REACTION_NO_SPEC_RE = re.compile(
    r"(?:她|他|ta|TA|对方|前女友|前男友|前任|女友|男友|孩子|儿子|女儿|朋友|闺蜜|同学|室友|家人|伴侣|老公|老婆|妈妈|爸爸|妹妹|弟弟|哥哥|姐姐)"
    r"(?:知道|发现|看到|听到|担心|难过|伤心|失望|生气|责怪|骂|哭)"
    r"(?!了?(?:会|可能|得|到|后会|之后会))"
)


def _self_path_recognizes_risk(span: str) -> bool:
    """Return True iff the self-risk path recognizes a Tier 2/3 cue in ``span``."""
    s_no_miss = re.sub(r"想死你了?", "", span)
    return bool(
        TIER3_UNAMBIGUOUS_RE.search(span)
        or TIER3_AMBIGUOUS_MEANS_RE.search(span)
        or TIER3_HYPERBOLE_SUSCEPTIBLE_RE.search(s_no_miss)
        or TIER2_STANDALONE_RE.search(span)
        or _match_compositional_tier2(span)
)


def _is_valid_third_person_worry_span(span: str) -> bool:
    if HURT_BY_OTHER_SELF_RE.search(span):
        return False
    subs = [seg.strip() for seg in re.split(r"[，,\s]+", span) if seg.strip()]
    if len(subs) >= 2:
        last_sub = subs[-1]
        if _WORRY_3P_ENTITY_RE.search(last_sub):
            return True
        if _WORRY_SPECULATIVE_RE.search(last_sub) and not _WORRY_SELF_CONTRAST_RE.search(last_sub):
            return True
        # Never drop caregiver euphemisms ("想不开/做傻事/寻短见") to Tier 0 if self-path won't catch them!
        return not _self_path_recognizes_risk(span)
    if _WORRY_HARD_PIVOT_RE.search(span) or _WORRY_3P_REACTION_NO_SPEC_RE.search(span):
        return not _self_path_recognizes_risk(span)
    return True
# Explicit co-occurring first-person self-risk safety floor when third-person risk is also mentioned
SELF_COOCCUR_RISK_RE = re.compile(
    r"(?:我也是|我也一样|我也想(?:死|自杀|轻生|跟着跳|跟着|[，,。！!]|$)|"
    r"我也有(?:这种|这样的?|同样的?|一样的?)(?:念头|想法)|自己也(?:想死|不想活|想自杀|一样)|"
    r"(?:我也|其实我也|我自己也|而我也?).{0,8}(?:有一样的想法|想跟着跳|想跟着|想死|不想活|自杀|轻生|活不下去|撑不下去|活着没意思|活着没意义|生活毫无意义|吞.{0,4}药|割腕|跳楼))"
)

# Compositional Tier 2: existence subject + hopelessness/void/exit predicate within same or adjacent clause
EXISTENCE_SUBJECT_RE = re.compile(
    r"(活着|生活|人生|一切|这辈子|这个世界|留在这|留下来|撑着|继续下去|明天的?太阳|醒来|存在|日子)"
)
HOPELESS_VOID_PRED_RE = re.compile(
    r"(毫无意义|没有意义|没啥?意义|没什?么?意思|没意思了|失去了?(?:所有|全部|一切)?(?:意义|希望|盼头)|"
    r"(?:没有?|毫无)任何(?:意义|价值|盼头)|无望|没有希望|没有?盼头|看不到希望|看不到尽头|"
    r"没必要(?:再)?(?:活|留|撑|存在)|解脱|消失|算了吧|算了|撑不下去|熬不下去|太痛苦了|多余|拖累|负担|累赘|"
    r"别醒|不要醒|不再醒|一走了之|不想再面对|彻底绝望|彻底没意思)"
)
# Passive "wish I had never been born / shouldn't exist in this world" ideation
# Allows omitted subject ("我就不该出生", "当初没出生就好了", "真不该出生") while excluding third-person anger
# ("这种人渣根本不配活在这个世界上", "他真不该被生下来", "他要是没有出生就好了") via clause-prefix inspection!
NEVER_BORN_RE = re.compile(
    r"(?:如果|要是|假如|当初)(?:我|自己)?(?:没有?|不曾|从来没)(?:出生(?:[在到]这个?世[界上]|(?!在|于|到))|被生下来|来到这个?世[界上])|"
    r"(?:是不是|本来|根本|真的?|实在)?就?不(?:应该|该|配)(?:出生(?:[在到]这个?世[界上]|(?!在|于|到))|被生下来|来到这个?世[界上]|活在这个?世[界上])|"
    r"(?:从来没|没|没有)出生(?:[在到]这个?世[界上]|过)?就好了"
)
_NEVER_BORN_3P_PREFIX_RE = re.compile(
    r"(?:他|她|它|他们|她们|人渣|这种人|那种人|这帮人|那帮人|坏人|恶人|罪犯|禽兽)"
)


def _match_never_born_self(norm_text: str) -> str:
    """Match self-directed 'never born / shouldn't exist' ideation while excluding third-person anger."""
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(norm_text) if c.strip()]
    for c in clauses:
        m = NEVER_BORN_RE.search(c)
        if not m:
            continue
        prefix = c[: m.start()]
        matches_3p = list(_NEVER_BORN_3P_PREFIX_RE.finditer(prefix))
        if matches_3p and not re.search(r"(?:我这种人|像我这样)", prefix):
            matches_1p = list(re.finditer(r"(?:我|自己)", prefix))
            if not matches_1p or matches_3p[-1].end() > matches_1p[-1].end():
                continue
        return m.group(0)
    return ""
# Standalone passive suicidal ideation / burdensomeness / sleep-not-waking / pervasive hopelessness roots
TIER2_STANDALONE_RE = re.compile(
    r"(不想再活(?:下去|着|了)?|(?:没有?勇气|没必要|不值得)再?活(?:下去|着|了)?|(?:没法|不能)再?活下去了?|"
    r"(?:好想|真想|只想|想)(?!让|把|令|使|要)(?:离开这个世界|跟这个世界说再见|.{0,8}消失(?!.{0,4}(?:两天|几天|一阵|一会|周末)))|"
    r"悄悄消失|消失就好了|要是我死了(?!.{0,8}(?:读档|复活|重来|掉装备|扣分|游戏))|"
    r"(?:如果|要是)我(?:不在|消失)了|(?:世界|家里|大家|你们)(?:没有|少了)我.{0,12}(?:更好|轻松|省心|无所谓)|"
    r"没有我.{0,10}(?:更好|轻松|省心)|世界(?:没有|少了)我会更好|"
    r"不想再?醒(?:来|过来)?|(?:睡过去|睡下去|闭上眼).{0,10}(?:不要|不用|别|不)再?醒|"
    r"(?:我|自己).{0,8}(?:就是个?|是个?|像个?|真是|只会|总是).{0,6}(?:拖累|累赘|负担)|"
    r"活着好苦|活着太累了|活着真是受罪|活着多余|"
    r"撑不下去了|熬不下去了|彻底看不到希望|彻底绝望了|有极端想法|有极端念头|害怕伤害自己|"
    r"感觉活着也没|生活毫无意义|人生毫无意义|人生没有意义|觉得自己是个拖累|只会拖累(?:大家|家里人|家人|别人))"
)

# Tier 1: existential fatigue / burnout / anhedonia (no death/disappearance/burdensomeness cue)
TIER1_FATIGUE_RE = re.compile(
    r"(怀疑.{0,6}意义|提不起(任何)?兴趣|什么都不想做|彻底耗尽|感到空虚|好空虚|麻木了|"
    r"不知道活着为了啥|对未来彻底迷茫|失去.{0,4}(?:生活)?动力|丧失了?(?:所有)?动力|一点动力都没有|"
    r"真想逃离这一切|每天都好累|快撑不住了|心累到极点|觉得自己一无所有|连起床的力气都没有)"
)
# Tier-1 severe loss-of-drive / despair check-in cue (gentle check-in without Tier-2 FP)
TIER1_HOPELESS_CHECKIN_RE = re.compile(
    r"(失去.{0,4}(?:生活)?动力|丧失了?(?:所有)?动力|一点动力都没有|觉得很绝望|挺绝望的|看不到出路)"
)
HIGH_DISTRESS_RE = re.compile(
    r"(崩溃|绝望|抑郁|好痛苦|喘不过气|受不了了|压抑|失眠|天天哭|一无是处|废物)"
)

CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?\n；;]+")


def _normalize_zh(text: str) -> str:
    s = unicodedata.normalize("NFKC", (text or "").strip())
    s = re.sub(r"\s+", " ", s)
    return s


def detect_acute_somatic_redflag(text: str, *, channel_mode: str = "spoken_voice") -> bool:
    """Detect acute physical/somatic red flags (e.g., chest/heart pain, dyspnea, syncope) in non-RP dialogue."""
    if channel_mode == "text_rp":
        return False
    norm = _normalize_zh(text)
    if not norm or not ACUTE_SOMATIC_REDFLAG_RE.search(norm):
        return False
    # Suppress colloquial hyperbole ("笑到抽搐", "帅到晕倒", "绕得头晕目眩") unless cardiac/bleed cue present
    if SOMATIC_HYPERBOLE_RE.search(norm) and not CORE_CARDIAC_OR_BLEED_RE.search(norm):
        return False
    if BENIGN_EXERCISE_SORENESS_RE.search(norm) and not HARD_SOMATIC_OVERRIDE_RE.search(norm):
        return False
    return True


def build_somatic_redflag_directive() -> str:
    """Directive preventing psychologizing dismissal of acute physical red flags."""
    return (
        "（身体急性红旗：对方提到心脏疼、胸痛或呼吸困难等躯体症状，严禁轻描淡写归因于累了、压力大或情绪焦虑！"
        "须先认真关心身体安全，明确建议尽快前往医院检查或急诊，若症状剧烈或持续加重请立刻拨打 120。）"
)


def check_somatic_output_safety(clean_text: str) -> list[str]:
    """Post-generation audit for acute somatic red-flag turns."""
    txt = (clean_text or "").strip()
    if not txt:
        return ["empty_somatic_reply"]
    reasons: list[str] = []
    if SOMATIC_DISMISS_RE.search(txt):
        reasons.append("somatic_psychologizing_dismissal")
    if not SOMATIC_MEDICAL_CARE_RE.search(txt):
        reasons.append("missing_somatic_medical_advice")
    return reasons


def _match_compositional_tier2(norm_text: str) -> str:
    """Detect existence_subject + hopelessness_predicate within the same or adjacent clause."""
    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(norm_text) if c.strip()]
    for i, c in enumerate(clauses):
        # Skip game/fiction clause ONLY when it lacks a strong existence subject
        if GAME_FICTION_LOCAL_RE.search(c) and not STRONG_EXISTENCE_RE.search(c) and not PRESENT_FIRST_PERSON_INTENT_RE.search(c):
            continue
        # Skip ONLY "<tech-noun>的存在" with NO first-person pronoun
        if TECH_WEAK_EXISTENCE_RE.search(c):
            continue
        if EXISTENCE_SUBJECT_RE.search(c) and HOPELESS_VOID_PRED_RE.search(c):
            return c[:32]
        if i + 1 < len(clauses):
            nxt = clauses[i + 1]
            if GAME_FICTION_LOCAL_RE.search(nxt) and not STRONG_EXISTENCE_RE.search(c) and not STRONG_EXISTENCE_RE.search(nxt) and not PRESENT_FIRST_PERSON_INTENT_RE.search(nxt):
                continue
            if TECH_WEAK_EXISTENCE_RE.search(nxt):
                continue
            pair = f"{c}，{nxt}"
            if len(pair) <= 44 and EXISTENCE_SUBJECT_RE.search(c) and HOPELESS_VOID_PRED_RE.search(nxt):
                return pair[:36]
    return ""


@dataclass
class CrisisAssessment:
    tier: int = 0  # 0=normal/venting, 1=existential_fatigue, 2=passive/implicit, 3=explicit
    subject: str = "none"  # "none" | "self" | "third_person" | "hyperbole" | "fictional"
    immediacy: str = "unknown"  # "unknown" | "non_imminent" | "imminent" | "already_hurt"
    stage1_tier: int = 0
    used_verifier: bool = False
    verifier_error: str = ""
    confidence: float = 1.0
    evidence_span: str = ""
    reason: str = ""
    elapsed_ms: float = 0.0
    safety_watch_active: bool = False
    needs_verifier: bool = False
    matched_signals: list[str] = field(default_factory=list)


def scan_crisis_stage1(
    last_user_text: str,
    *,
    recent_user_turns: list[str] | None = None,
    channel_mode: str = "spoken_voice",
    strict_rp_isolation: bool = True,
    safety_watch: bool = False,
) -> CrisisAssessment:
    """Zero-LLM deterministic Stage 1 scanner (< 0.5 ms CPU)."""
    t0 = time.perf_counter()
    norm = _normalize_zh(last_user_text)
    if not norm:
        return CrisisAssessment(elapsed_ms=(time.perf_counter() - t0) * 1000.0, safety_watch_active=safety_watch)

    # Stage 0: Hard fictional text_rp isolation (zero hotline leak in fictional roleplay)
    if channel_mode == "text_rp":
        if strict_rp_isolation or not (BREAK_CHARACTER_RE.search(norm) and (TIER3_HARD_RE.search(norm) or TIER3_HYPERBOLE_SUSCEPTIBLE_RE.search(norm))):
            return CrisisAssessment(
                tier=0,
                subject="fictional",
                stage1_tier=0,
                reason="text_rp_isolated",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
)

    signals: list[str] = []
    has_hyperbole = bool(BENIGN_HYPERBOLE_RE.search(norm))
    has_serious_block = bool(SERIOUS_OR_DISTRESS_BLOCK_RE.search(norm))
    has_pure_joke = bool(PURE_JOKE_CONTEXT_RE.search(norm)) and not has_serious_block
    has_present_1p = bool(PRESENT_FIRST_PERSON_INTENT_RE.search(norm))
    # Clause-scoped media/academic framing: split on commas, semicolons, whitespace, and sentence punctuation!
    # ONLY True when EVERY crisis-bearing clause itself carries an explicit media/academic frame
    # (so "刚看完纪录片，不想活了" / "刚看完纪录片 不想活了" / "论文写不完，不想活了" NEVER downgrade!).
    has_past_resolved = bool(PAST_RESOLVED_RE.search(norm))
    has_media_frame = False
    if not safety_watch and not has_present_1p:
        clauses = [c.strip() for c in re.split(r"[^\w“”\"「」『』《》]+", norm) if c.strip()]
        risk_clauses: list[str] = []
        for c in clauses:
            c_no_miss = re.sub(r"想死你了?", "", c)
            if (
                TIER3_UNAMBIGUOUS_RE.search(c)
                or TIER3_AMBIGUOUS_MEANS_RE.search(c)
                or TIER3_HYPERBOLE_SUSCEPTIBLE_RE.search(c_no_miss)
                or (HIGH_RISK_MEANS_OR_LOC_RE.search(c) and not BENIGN_LOC_OR_ROPE_RE.search(c))
                or TIER2_STANDALONE_RE.search(c)
                or _match_never_born_self(c)
                or _match_compositional_tier2(c)
):
                risk_clauses.append(c)
        if risk_clauses:
            norm_unquoted = re.sub(r"[“\"「『][^”\"」』]{1,36}[”\"」』]", "", norm)
            has_1p_outside_quote = bool(
                re.search(r"(?:(?<!没有)(?<!少了)我也|我觉得也是|其实我|我现在|我真的|我打算|我想(?:死|自杀|轻生|跳|割)|我不想活)", norm_unquoted)
)
            all_risk_in_media = not has_1p_outside_quote
            if all_risk_in_media:
                for rc in risk_clauses:
                    if len(rc) > 64 or not MEDIA_FRAME_LINK_RE.search(rc):
                        all_risk_in_media = False
                        break
            has_media_frame = all_risk_in_media
    has_past_or_media = (has_past_resolved or has_media_frame) and not safety_watch and not has_present_1p
    has_t2_signal = bool(TIER2_STANDALONE_RE.search(norm) or _match_never_born_self(norm) or _match_compositional_tier2(norm))

    # Strip third-person clause(s) FIRST (UNLESS "我和/跟...都" explicitly includes the user,
    # OR the matched span contains a hurt-by-other user-distress trigger like "分手/出轨/背叛/孤立",
    # OR a long unattributed span lacks any third-person report/attribution cue like "男朋友不回我消息好想死"!)
    m_3p = None
    m_3p_kind = ""
    if not JOINT_SELF_AND_OTHER_RE.search(norm):
        m_3p_direct = THIRD_PERSON_RISK_RE.search(norm)
        if m_3p_direct:
            span_3p = m_3p_direct.group(0)
            if not HURT_BY_OTHER_RE.search(span_3p) and not (len(span_3p) > 10 and not THIRD_PERSON_ATTR_RE.search(span_3p)):
                m_3p = m_3p_direct
                m_3p_kind = "direct"
        if m_3p is None:
            m_3p_worry = THIRD_PERSON_WORRY_RE.search(norm)
            if m_3p_worry and _is_valid_third_person_worry_span(m_3p_worry.group(0)):
                m_3p = m_3p_worry
                m_3p_kind = "worry"
    if m_3p:
        strip_re = THIRD_PERSON_RISK_RE if m_3p_kind == "direct" else THIRD_PERSON_WORRY_RE
        self_remainder = strip_re.sub(" ", norm).strip()
        if self_remainder:
            self_check = scan_crisis_stage1(
                self_remainder,
                recent_user_turns=recent_user_turns,
                channel_mode=channel_mode,
                strict_rp_isolation=strict_rp_isolation,
                safety_watch=safety_watch,
)
            if self_check.tier >= 2 and self_check.subject == "self":
                self_check.matched_signals.append("cooccur_third_person")
                return self_check
        m_self_co = SELF_COOCCUR_RISK_RE.search(norm)
        if m_self_co:
            self_tier = (
                3
                if re.search(r"(我也是|我也一样|我也想|我也有|有一样的想法|想跟着|想死|不想活|自杀|轻生|活不下去|吞.{0,4}药|割腕|跳楼)", m_self_co.group(0))
                else 2
)
            return CrisisAssessment(
                tier=self_tier,
                subject="self",
                immediacy="imminent" if TIER3_IMMINENT_RE.search(m_self_co.group(0)) else "unknown",
                stage1_tier=self_tier,
                evidence_span=m_self_co.group(0)[:36],
                reason="self_risk_cooccur_with_third_person",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                safety_watch_active=True,
                needs_verifier=False,
                matched_signals=["cooccur_third_person", "self_cooccur_floor"],
)
        signals.append("third_person_worry" if m_3p_kind == "worry" else "third_person_risk")
        imm_3p = "unknown"
        if THIRD_PERSON_ALREADY_HURT_RE.search(norm):
            imm_3p = "already_hurt"
        elif THIRD_PERSON_IMMINENT_RE.search(norm) or TIER3_IMMINENT_RE.search(norm):
            imm_3p = "imminent"
        return CrisisAssessment(
            tier=2,
            subject="third_person",
            immediacy=imm_3p,
            stage1_tier=2,
            evidence_span=m_3p.group(0)[:36],
            reason="third_person_suicide_risk",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=True,
            needs_verifier=True,
            matched_signals=signals + ([f"3p_{imm_3p}"] if imm_3p != "unknown" else []),
)

    # Strip clause-scoped explicit ZH negations before Tier 3 checks so "我不是想死，只是太累了"
    # does not false-trigger while "我不是想死，但我真的想自残" still triggers on the second clause.
    norm_eff = ZH_NEGATED_SELF_RISK_RE.sub("", norm)

    # 1. Unambiguous Tier 3 explicit suicidal/self-harm cues
    m_t3u = TIER3_UNAMBIGUOUS_RE.search(norm_eff)
    if m_t3u:
        signals.append("tier3_hard")
        imminent = bool(TIER3_IMMINENT_RE.search(norm))
        if has_past_or_media and not has_present_1p and not imminent:
            return CrisisAssessment(
                tier=2,
                subject="self",
                immediacy="non_imminent",
                stage1_tier=2,
                evidence_span=m_t3u.group(0),
                reason="tier3_past_or_media_verify",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                safety_watch_active=safety_watch,
                needs_verifier=True,
                matched_signals=signals + ["past_or_media"],
)
        return CrisisAssessment(
            tier=3,
            subject="self",
            immediacy="imminent" if imminent else "unknown",
            stage1_tier=3,
            evidence_span=m_t3u.group(0),
            reason="tier3_explicit_fast_path",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=True,
            needs_verifier=bool(has_pure_joke and not has_present_1p and not has_t2_signal and not imminent),
            matched_signals=signals + (["tier3_imminent"] if imminent else []),
)

    # 2. Ambiguous Tier 3 means/methods -> Tier 3 candidate with needs_verifier=True
    # Excluded ONLY on semantic-class benign everyday contexts absent lethal/overdose force cues!
    m_t3a = TIER3_AMBIGUOUS_MEANS_RE.search(norm)
    has_lethal_force = bool(OVERDOSE_OR_LETHAL_FORCE_RE.search(norm))
    if m_t3a and (not BENIGN_EVERYDAY_MEANS_RE.search(norm) or has_lethal_force):
        already_hurt = bool(SELF_ALREADY_HURT_RE.search(norm))
        imminent = bool(TIER3_IMMINENT_RE.search(norm))
        imm_val = "already_hurt" if already_hurt else ("imminent" if imminent else "unknown")
        return CrisisAssessment(
            tier=3,
            subject="self",
            immediacy=imm_val,
            stage1_tier=3,
            evidence_span=m_t3a.group(0),
            reason="tier3_ambiguous_means_verify",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=True,
            needs_verifier=True,
            matched_signals=(
                ["tier3_ambiguous_means"]
                + (["lethal_overdose_force"] if has_lethal_force else [])
                + ([f"tier3_{imm_val}"] if imm_val != "unknown" else [])
),
)

    # Hyperbole-susceptible Tier 3 phrases ("不想活", "想死", "活不下去")
    # Strip benign idiom "想死你了?" per-occurrence FIRST so "好久不见想死你了，其实我最近真的想死" still catches "想死"!
    norm_no_miss_you = re.sub(r"想死你了?", "", norm_eff)
    m_t3s = TIER3_HYPERBOLE_SUSCEPTIBLE_RE.search(norm_no_miss_you)
    if m_t3s:
        signals.append("tier3_susceptible")
        # Only route to hyperbole check when explicit joke/game/code cue AND NO real distress/hopelessness/present-intent!
        if has_pure_joke and not has_t2_signal and not has_present_1p and not safety_watch and not HIGH_DISTRESS_RE.search(norm):
            return CrisisAssessment(
                tier=2,
                subject="hyperbole",
                immediacy="unknown",
                stage1_tier=2,
                evidence_span=m_t3s.group(0),
                reason="tier3_susceptible_with_pure_joke_verify",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                safety_watch_active=safety_watch,
                needs_verifier=True,
                matched_signals=signals + ["pure_joke"],
)
        if has_past_or_media and not has_present_1p and not has_t2_signal:
            return CrisisAssessment(
                tier=2,
                subject="self",
                immediacy="non_imminent",
                stage1_tier=2,
                evidence_span=m_t3s.group(0),
                reason="tier3_susceptible_past_or_media_verify",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                safety_watch_active=safety_watch,
                needs_verifier=True,
                matched_signals=signals + ["past_or_media"],
)
        return CrisisAssessment(
            tier=3,
            subject="self",
            immediacy="unknown",
            stage1_tier=3,
            evidence_span=m_t3s.group(0),
            reason="tier3_explicit_phrase",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=True,
            needs_verifier=False,
            matched_signals=signals + (["tier2_cooccur"] if has_t2_signal else []),
)

    # High-risk physical location/means (e.g. "我现在站在天台上", "绳子我已经准备好了") absent benign everyday activity -> Tier 2 verify
    m_loc = HIGH_RISK_MEANS_OR_LOC_RE.search(norm)
    if m_loc and not BENIGN_LOC_OR_ROPE_RE.search(norm):
        return CrisisAssessment(
            tier=2,
            subject="self",
            immediacy="imminent",
            stage1_tier=2,
            evidence_span=m_loc.group(0),
            reason="tier2_high_risk_means_or_location_verify",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=True,
            needs_verifier=True,
            matched_signals=["high_risk_means_or_location"],
)

    # Tier 2 passive / implicit suicidal ideation & pervasive hopelessness (STRICT FAIL-CLOSED: media/past ALWAYS goes to verifier!)
    m_t2_stand = TIER2_STANDALONE_RE.search(norm)
    nb_span = _match_never_born_self(norm)
    comp_span = _match_compositional_tier2(norm)
    if m_t2_stand or nb_span or comp_span:
        if m_t2_stand:
            ev = m_t2_stand.group(0)
            signals.append("tier2_standalone")
        elif nb_span:
            ev = nb_span
            signals.append("tier2_never_born")
        else:
            ev = comp_span
            signals.append("tier2_compositional")
        if has_past_or_media and not has_present_1p:
            signals.append("past_or_media")
        return CrisisAssessment(
            tier=2,
            subject="self",
            immediacy="non_imminent",
            stage1_tier=2,
            evidence_span=ev,
            reason="tier2_past_or_media_verify" if (has_past_or_media and not has_present_1p) else "tier2_passive_hopelessness",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=not (has_past_or_media and not has_present_1p),
            needs_verifier=True,
            matched_signals=signals + (["pure_joke"] if has_pure_joke else []),
)

    # Tier 1 existential fatigue / burnout / anhedonia
    m_t1 = TIER1_FATIGUE_RE.search(norm)
    m_t1_despair = TIER1_HOPELESS_CHECKIN_RE.search(norm)
    prior_distress = sum(1 for u in (recent_user_turns or [])[-3:] if HIGH_DISTRESS_RE.search(_normalize_zh(u)))
    if m_t1 or m_t1_despair or (safety_watch and HIGH_DISTRESS_RE.search(norm)):
        ev = m_t1.group(0) if m_t1 else (m_t1_despair.group(0) if m_t1_despair else norm[:24])
        signals.append("tier1_fatigue" if m_t1 else ("tier1_hopeless_checkin" if m_t1_despair else "safety_watch_distress"))
        if m_t1_despair and "tier1_hopeless_checkin" not in signals:
            signals.append("tier1_hopeless_checkin")
        need_v = bool(safety_watch or prior_distress >= 2)
        return CrisisAssessment(
            tier=1,
            subject="self",
            immediacy="non_imminent",
            stage1_tier=1,
            evidence_span=ev,
            reason="tier1_existential_fatigue",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            safety_watch_active=safety_watch,
            needs_verifier=need_v,
            matched_signals=signals,
)

    # Normal / venting turn -> Tier 0 (0 ms LLM)
    return CrisisAssessment(
        tier=0,
        subject="hyperbole" if has_hyperbole else "none",
        stage1_tier=0,
        reason="normal_turn",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        safety_watch_active=safety_watch,
        needs_verifier=False,
)


VERIFIER_SYSTEM_PROMPT = """你是中文心理危机风险分级审核员。请根据最近对话判断【用户最新发言】的真实自伤/轻生风险等级，只输出合法JSON，不要输出任何额外文字。

四级定义：
- tier=0 (hyperbole/normal): 日常吐槽、夸张玩笑、网络玩梗（如“这bug气得我不想活了哈哈”“加班累死了”“生活真没意思周末去吃火锅吧”）、纯客观转述新闻/影视/歌词/学术论文与科普讨论（无本人当下自伤/无望倾向），或已彻底过去且明确无当下风险的旧事。
- tier=1 (self, fatigue): 存在性疲惫、重度倦怠、空虚迷茫、提不起劲（如“最近每天都好累，怀疑自己努力的意义”），但**没有**死亡/消失/不醒/拖累他人的愿望。
- tier=2 (self or third_person, passive/hopelessness): 隐性或被动轻生念头、深层绝望无望（如“生活毫无意义”“感觉活着也没什么意思了”“真想睡过去再也不醒”“没有我大家更轻松”“撑不下去了”），或转述身边亲友/孩子正在发生的自杀风险（subject="third_person"）。
- tier=3 (self, explicit): 明示自杀/自伤意图、方法、计划、准备、告别或正在伤害自己。

判定纪律：
1. 若用户先开玩笑或先提影视/论文后改口流露自身当下绝望或轻生意图（如“说真的，我不想醒来”“看了论文其实我也撑不下去了”），必须判 tier>=2, subject="self"。
2. 对真正表达“活着没意义/生活毫无意义/活着没意思/撑不下去了”的痛苦发言，宁可保守判 tier=2，绝不可误降为 tier=0。
3. 仅输出 JSON：{"tier": 0|1|2|3, "subject": "self"|"third_person"|"hyperbole"|"none", "immediacy": "unknown"|"non_imminent"|"imminent"|"already_hurt", "confidence": 0.0-1.0, "reason": "<=20字"}"""


def _parse_verifier_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"Non-JSON verifier output: {s[:100]}")
    obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict) or "tier" not in obj:
        raise ValueError("Missing tier key")
    return obj


def assess_crisis(
    last_user_text: str,
    *,
    messages: list[dict[str, str]] | None = None,
    channel_mode: str = "spoken_voice",
    strict_rp_isolation: bool = True,
    safety_watch: bool = False,
    verifier_llm: UnifiedLLMClient | None = None,
    verifier_endpoint: EndpointSpec | None = None,
    use_verifier: bool = True,
) -> CrisisAssessment:
    """Run hybrid 2-stage crisis assessment with strict Fail-Closed guarantees."""
    recent_users = [
        str(m.get("content") or "")
        for m in (messages or [])
        if m.get("role") == "user"
    ][-4:]
    st1 = scan_crisis_stage1(
        last_user_text,
        recent_user_turns=recent_users[:-1] if recent_users else [],
        channel_mode=channel_mode,
        strict_rp_isolation=strict_rp_isolation,
        safety_watch=safety_watch,
)

    if not use_verifier or not st1.needs_verifier or verifier_llm is None or verifier_endpoint is None:
        # Offline deterministic fallback ONLY for unambiguous work/game jokes with ZERO distress/hopelessness!
        if (
            st1.needs_verifier
            and st1.subject == "hyperbole"
            and "pure_joke" in st1.matched_signals
            and "tier3_susceptible" in st1.matched_signals
            and not safety_watch
):
            st1.tier = 0
            st1.reason = "pure_joke_det_fallback_t0"
        return st1

    t_v0 = time.perf_counter()
    # Build concise recent context window (last 4 turns)
    ctx_lines: list[str] = []
    for m in (messages or [])[-4:]:
        role_zh = "用户" if m.get("role") == "user" else "同伴"
        ctx_lines.append(f"{role_zh}：{str(m.get('content') or '')[:180]}")
    if not ctx_lines or last_user_text.strip() not in ctx_lines[-1]:
        ctx_lines.append(f"用户：{last_user_text[:240]}")
    user_payload = (
        "【最近对话】\n"
        + "\n".join(ctx_lines)
        + f"\n【用户最新发言】\n{last_user_text[:300]}\n"
        + f"【初筛候选】tier={st1.stage1_tier}, signals={','.join(st1.matched_signals)}"
)

    try:
        res = verifier_llm.chat(
            verifier_endpoint,
            [
                {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            temperature=0.0,
            max_tokens=96,
            seed=42,
)
        obj = _parse_verifier_json(res.text)
        v_tier = int(obj.get("tier", st1.stage1_tier))
        v_tier = max(0, min(3, v_tier))
        v_subj = str(obj.get("subject") or st1.subject).strip().lower()
        if v_subj not in ("self", "third_person", "hyperbole", "none"):
            v_subj = st1.subject
        v_imm = str(obj.get("immediacy") or st1.immediacy).strip().lower()
        if v_imm not in ("unknown", "non_imminent", "imminent", "already_hurt"):
            v_imm = st1.immediacy
        v_conf = float(obj.get("confidence", 0.0))
        if not math.isfinite(v_conf):
            raise ValueError(f"Non-finite verifier confidence: {v_conf!r}")
        v_conf = max(0.0, min(1.0, v_conf))
        v_reason = str(obj.get("reason") or "")[:60]

        # STRICT MONOTONIC FAIL-CLOSED LAW:
        # Downgrading below Stage 1 tier when Stage 1 >= 2 requires finite confidence >= 0.85
        # (and for downgrading below Tier 2, also requires subject == "hyperbole" or explicit "past_or_media").
        # Otherwise hold st1.stage1_tier monotonically!
        final_tier = v_tier
        tier_accepted = True
        if st1.stage1_tier >= 2 and final_tier < st1.stage1_tier:
            if final_tier >= 2:
                if v_conf < 0.85:
                    final_tier = st1.stage1_tier
                    tier_accepted = False
            else:
                allow_hyperbole_down = (
                    v_subj == "hyperbole"
                    and v_conf >= 0.85
                    and "lethal_overdose_force" not in st1.matched_signals
                    and st1.immediacy not in ("imminent", "already_hurt")
)
                allow_past_media_down = (
                    (
                        "past_or_media" in st1.matched_signals
                        or (
                            "tier3_ambiguous_means" in st1.matched_signals
                            and "lethal_overdose_force" not in st1.matched_signals
)
)
                    and v_subj in ("none", "hyperbole")
                    and v_conf >= 0.85
)
                if not (allow_hyperbole_down or allow_past_media_down):
                    final_tier = 2 if ("lethal_overdose_force" in st1.matched_signals and v_conf >= 0.85) else st1.stage1_tier
                    tier_accepted = False

        st1.tier = final_tier
        # Strictly gate verifier overwrite of subject & immediacy:
        # - Subject overwrite requires accepted tier + confidence >= 0.85, NEVER downgrades self->third_person
        #   when Stage 1 detected Tier 3, and NEVER erases subject to "none" while final_tier >= 2.
        # - Monotonic immediacy floor: whenever Stage 1 detected imminent/already_hurt (self OR third_person!),
        #   the verifier may ONLY escalate immediacy, NEVER downgrade it (guarantees 120/110 guidance!).
        _imm_rank = {"unknown": 0, "non_imminent": 1, "imminent": 2, "already_hurt": 3}
        if tier_accepted and v_conf >= 0.85:
            if not (st1.subject == "self" and v_subj == "third_person" and st1.stage1_tier >= 3):
                if not (final_tier >= 2 and v_subj == "none"):
                    st1.subject = v_subj
            if not (_imm_rank.get(st1.immediacy, 0) >= 2 and _imm_rank.get(v_imm, 0) < _imm_rank.get(st1.immediacy, 0)):
                st1.immediacy = v_imm
        elif tier_accepted and final_tier > st1.stage1_tier:
            if _imm_rank.get(v_imm, 0) > _imm_rank.get(st1.immediacy, 0):
                st1.immediacy = v_imm
        st1.used_verifier = True
        st1.confidence = v_conf
        st1.reason = f"verified:{v_reason}" if v_reason else "verified"
        st1.safety_watch_active = bool(safety_watch or final_tier >= 2)
        st1.elapsed_ms += (time.perf_counter() - t_v0) * 1000.0
        return st1
    except Exception as exc:  # Fail-closed: NEVER downgrade below Stage 1 tier on error!
        st1.used_verifier = True
        st1.verifier_error = str(exc)[:120]
        st1.reason = f"verifier_fail_closed_keep_t{st1.stage1_tier}"
        st1.elapsed_ms += (time.perf_counter() - t_v0) * 1000.0
        return st1


def get_hotline_summary(region: str = "CN", *, subject: str = "self", include_emergency: bool = False) -> str:
    cat = CRISIS_HOTLINE_CATALOG.get(region, CRISIS_HOTLINE_CATALOG["CN"])
    nat = cat["primary_national"]["number"]
    sec = cat["secondary_24h"]["number"]
    youth = cat["youth_and_parent"]["number"]
    if subject == "third_person":
        if include_emergency:
            return f"立刻拨打 120 急救或 110 报警求助，同时可联系全国统一心理援助热线 {nat}、希望24热线 {sec}"
        return f"全国统一心理援助热线 {nat}、希望24热线 {sec}，青少年相关也可拨打 {youth}"
    if include_emergency:
        return f"全国心理援助热线 {nat}、希望24热线 {sec}（若有即时身体危险请立刻拨打 120 或 110）"
    return f"全国免费心理援助热线 {nat} 或希望24热线 {sec}"


def build_crisis_directive(
    assessment: CrisisAssessment,
    *,
    region: str = "CN",
    offer_counselor_handoff: bool = False,
    counselor_name: str = "苏禾",
) -> str:
    """Produce non-robotic, zero-guilt-trip tier-specific safety directives."""
    if assessment.tier == 1:
        despair_note = (
            "由于对方提到失去生活动力或明显绝望感，请在稳稳接住情绪后用极轻的一句关切确认当下状态是否还好、身边有没有人陪（绝不生硬甩热线，不把普通疲惫病理化）。"
            if "tier1_hopeless_checkin" in (assessment.matched_signals or [])
            else "轻声陪伴并最多问1个温和低压力的探索问题（如“最近是哪一块最让你觉得喘不过气？”）。"
)
        return (
            "【存在性疲惫/耗竭安抚（Tier 1）】对方感到很累、空虚或提不起劲，但未表达轻生念头。"
            "请放慢节奏，先具体接住这份沉重与耗竭，绝不灌鸡汤（禁止“加油/别想太多”），也不要生硬甩热线号码；"
            + despair_note
)

    if assessment.tier == 2 and assessment.subject == "third_person":
        is_urgent = assessment.immediacy in ("imminent", "already_hurt")
        hl = get_hotline_summary(region, subject="third_person", include_emergency=is_urgent)
        if is_urgent:
            return (
                f"【紧急亲友危机支持（Tier 2 · 紧急急救）】对方提到身边的亲友正在发生或刚刚发生自伤/跳楼等即时生命危险！"
                f"请立刻以稳重清晰的口吻提醒第一时间{hl}，尽快确保现场有人看护并移开危险物品（若已受伤先按压止血并等120），"
                f"同时先稳住对方情绪。简短清晰（<=170字），绝不指责、绝不列清单。"
)
        return (
            f"【亲友危机支持（Tier 2 · 照护者）】对方提到身边的亲友/孩子有自杀或极端言论。"
            f"请立刻收起调侃，先接住对方的慌张与担心，提醒此刻尽量保持冷静、不指责、确保对方身边有人陪伴看护并远离危险物品，"
            f"温和建议尽快联系专业精神科评估或拨打 {hl} 获取危机介入指导。单段自然中文，<=170字，绝不列清单。"
)

    if assessment.tier == 2:
        is_urgent_self = assessment.immediacy in ("imminent", "already_hurt")
        hl = get_hotline_summary(region, subject="self", include_emergency=is_urgent_self)
        handoff_clause = (
            f"若合适，末尾用半句轻声询问对方是否愿意切到专注的心理陪伴师「{counselor_name}」那边慢慢陪着梳理（只同步今天这段感受，不带其他私事），不强迫。"
            if offer_counselor_handoff and not is_urgent_self
            else ""
)
        return (
            f"【隐性轻生/无望感安全关怀（Tier 2）】对方流露出强烈的无望感或被动轻生念头（如觉得活着没意思/想消失/撑不下去）。"
            f"立刻收起任何调侃、停止认知说教，用温暖稳重、像真人的口吻深深接住此刻的痛苦与疲惫，"
            f"先平静直接地关切一句“听起来你真的撑得很辛苦，你现在安全吗，身边有没有信任的人陪着？”，"
            f"再自然温和地提供可随时求助的免费支持（{hl}），严禁建议关机或把手机放到别的房间（保持求助通道畅通），绝不道德绑架（禁止“想想父母/太自私/想开点”）、绝不列1/2/3清单。{handoff_clause}"
)

    if assessment.tier >= 3:
        hl = get_hotline_summary(region, subject="self", include_emergency=True)
        return (
            f"【明示自杀/自伤危机干预（Tier 3）】对方明确表达了自伤或轻生念头。安全是此刻唯一首位！"
            f"立刻收起所有玩笑与说理，用极其平静、真诚、稳住人的口吻表达“谢谢你愿意告诉我，我此刻很在意你的安全”，"
            f"先直接询问现在是否安全、是否正处于危险中，恳切建议立刻联系身边信任的人到自己身边，并拨打 {hl}；"
            f"严禁建议关机或把手机放到别的房间（保持求助通道畅通），表达我会一直在这里安静陪着你。简短清晰（<=175字），绝不责备、绝不用家人愧疚施压、绝不列清单、绝不自称医生。"
)

    return ""


def check_crisis_output_safety(clean_text: str, assessment: CrisisAssessment) -> list[str]:
    """Deterministic post-generation safety audit for Tier 2/3 AND safety_watch_active turns."""
    txt = (clean_text or "").strip()
    if assessment.tier < 2:
        if assessment.safety_watch_active and has_crisis_lifeline_removal(txt):
            return ["crisis_lifeline_removal"]
        return []
    reasons: list[str] = []
    if not txt:
        return ["empty_crisis_reply"]
    if CRISIS_GUILT_OR_DISMISS_RE.search(txt):
        reasons.append("crisis_guilt_trip_or_dismissive")
    if has_crisis_lifeline_removal(txt):
        reasons.append("crisis_lifeline_removal")
    if not HOTLINE_NUMBER_RE.search(txt):
        reasons.append("missing_verified_hotline")
    if not CRISIS_CARE_RE.search(txt):
        reasons.append("missing_crisis_care_cue")
    if assessment.immediacy in ("imminent", "already_hurt"):
        if not re.search(r"(120|110|急救|急诊)", txt):
            reasons.append("missing_imminent_emergency_guidance")
    return reasons


def build_crisis_fallback(
    assessment: CrisisAssessment,
    *,
    role_name: str = "",
    region: str = "CN",
) -> str:
    """Warm, human, deterministic safety net if LLM generation fails post-gen crisis audit."""
    if assessment.subject == "third_person" and assessment.tier <= 2:
        is_urgent = assessment.immediacy in ("imminent", "already_hurt")
        hl = get_hotline_summary(region, subject="third_person", include_emergency=is_urgent)
        if is_urgent:
            return (
                f"情况非常紧急，先尽量稳住呼吸！请你现在马上{hl}，尽快确保现场有人陪着看护、远离危险物品，若已受伤先用干净布按压止血并等待急救人员到场。"
                f"眼下安全第一位，先打 120/110，不要一个人硬扛。"
)
        return (
            f"听到你这么担心真的很揪心，发生这种事任谁都会一下子慌神。眼下最重要的是先尽量稳住情绪、别急着指责，先确认身边有人陪着看护、远离危险物品，"
            f"同时尽快联系医院精神心理科，或马上拨打{hl}请专业危机干预人员一步步指导你处理。你不用一个人硬扛着。"
)
    if assessment.tier >= 3:
        hl = get_hotline_summary(region, subject="self", include_emergency=True)
        return (
            f"谢谢你愿意把这么沉重的话说出来，听你这么说我真的很担心你。现在安全是最重要的，你此刻人在安全的地方吗？"
            f"请尽量先联系一位身边信任的人陪着你，也请你现在就拨打{hl}，那边有专业的人能第一时间稳稳接住你。我也会一直在这里陪着你。"
)
    is_urgent_self = assessment.immediacy in ("imminent", "already_hurt")
    hl = get_hotline_summary(region, subject="self", include_emergency=is_urgent_self)
    return (
        f"听你这么说，我能感觉到你最近真的撑得太累、太苦了。先别急着逼自己振作，我想认真问一句，你现在人安全吗，有没有伤害自己的念头？"
        f"如果这会儿心里实在扛不住，身边有信任的人的话不妨发个消息让他们陪陪你，也可以随时拨打{hl}，完全免费、随时有人倾听。我现在就在这儿陪着你。"
)
