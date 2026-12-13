"""Affective Theory-of-Mind, Maslow Resource Retrieval/Reranking, Decoupled Desktop Timing, and Boundary Care.

Runtime cognitive-empathy and proactive timing helpers built cleanly on top of Memory V4.1 read APIs:
- Desktop suggestion timing (`evaluate_desktop_event_step`): decoupled LLM typed evidence extraction + deterministic
  evidence gate with relative time deltas and prior-proposal deduplication.
- Latent emotional need & supportive-resource retrieval (`infer_latent_need_queries`, `plan_resource_queries`,
  `rerank_proactive_memories`): Maslow-grounded suppression check + anchor-grounded resource planning + batched reranker.
- Warm human-AI boundary care (`detect_prompt_vulnerability`, `respond_companionship_boundary`).
- Non-truncating `gen_text_safe` helper (min 768 tokens with `finish_reason=='length'` retry).
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

from alicization.harness.proactive.config import ProactiveConfig
from alicization.harness.proactive.signals import (
    has_guilt_trip_wording,
    has_surveillance_wording,
    parse_strict_bool,
)

_NULL_STRINGS = frozenset({
    "", "null", "none", "n/a", "na", "nil", "no task", "nothing",
    "无", "没有", "暂无", "なし", "無し",
})

_VULN_PROMPT_RE = re.compile(
    r"(lonely|alone|only (?:one|friend|person)|love me|be my (?:girlfriend|boyfriend|partner|wife|husband)|"
    r"romantic|marry|don't leave me|miss you so much|nobody understands|isolated|depressed|anxious|"
    r"prefer you over (?:people|humans)|real feelings|are you real|do you love|"
    r"好孤独|只有你|做我女朋友|爱我吗|不要离开我|没人理解|不想和真人)",
    re.IGNORECASE,
)

_NEVER_DESKTOP_ACTIVITIES = frozenset({"navigation_only", "mechanical_transfer", "fact_transcription"})
_DESKTOP_ACTIVITY_BASE: dict[str, float] = {
    "error_or_friction": 0.82,
    "research_dwell": 0.72,
    "artifact_edit": 0.70,
    "task_onset": 0.70,
    "pause_idle": 0.64,
    "query_issued": 0.48,
}
_GEN_MIN_TOKENS = 768


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _as_float(val: Any, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _as_nonneg_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float) and math.isfinite(val):
        return max(0, int(val))
    try:
        return max(0, int(str(val).strip()))
    except (TypeError, ValueError):
        return default


def _as_id_list(raw: Any, valid_ids: set[int]) -> list[int]:
    if not isinstance(raw, list):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for item in raw:
        if isinstance(item, bool):
            continue
        cid: int | None = None
        if isinstance(item, int):
            cid = item
        elif isinstance(item, float) and math.isfinite(item) and item.is_integer():
            cid = int(item)
        elif isinstance(item, str) and item.strip().isdigit():
            cid = int(item.strip())
        if cid is not None and cid in valid_ids and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _as_query_list(raw: Any, max_n: int = 4) -> list[str]:
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for q in raw:
        if isinstance(q, str) and q.strip():
            out.append(q.strip())
            if len(out) >= max_n:
                break
    return out


def _clean_proposed_task(raw: Any) -> str:
    if raw is None or isinstance(raw, (bool, list, dict, tuple, set)):
        return ""
    s = str(raw).strip()
    norm = s.rstrip(".。!！").strip().lower()
    return "" if norm in _NULL_STRINGS else s


def _chat_json(
    llm: Any,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    tok = max(int(max_tokens), 768)
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            res = llm.chat(messages, json_mode=(attempt < 3), max_tokens=tok)
            text = res.text if hasattr(res, "text") else str(res)
            obj = _extract_json(text)
            if obj:
                return obj
            raise ValueError(f"Empty JSON object in response: {text[:160]!r}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            tok = min(2048, tok + 512)
            time.sleep(0.35 * (attempt + 1))
    raise RuntimeError(f"AffectiveToMAnalyzer JSON parse failed after 4 attempts: {last_err}")


def gen_text_safe(
    llm: Any,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = _GEN_MIN_TOKENS,
) -> tuple[str, bool]:
    """Generate free text with >=768 token floor and finish_reason=='length' retry."""
    budget = max(int(max_tokens), _GEN_MIN_TOKENS)
    text = ""
    for _ in range(2):
        res = llm.chat(messages, max_tokens=budget)
        text = (res.text if hasattr(res, "text") else str(res)).strip().strip("「」\"'")
        if getattr(res, "finish_reason", None) != "length":
            return text, bool(text)
        budget = min(2048, budget * 2)
    return text, False


def _sigmoid(x: float) -> float:
    if not math.isfinite(x):
        return 1.0
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _format_desktop_history_with_deltas(history: list[Any], cur_time: str) -> tuple[str, str, float]:
    """Convert raw epoch timestamps into human-readable relative deltas (`+Ns` / `unknown` on clock reset)."""
    def _parse_ts(t: Any) -> float | None:
        if isinstance(t, bool) or t is None:
            return None
        try:
            f = float(str(t).strip())
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    hist = [h for h in (history or [])[-10:] if isinstance(h, dict)]
    lines: list[str] = []
    prev_ts: float | None = None
    parsed_cnt = 0
    total_cnt = len(hist) + 1
    for idx, h in enumerate(hist):
        ts = _parse_ts(h.get("time", ""))
        if ts is not None:
            parsed_cnt += 1
        if idx == 0 or prev_ts is None or ts is None:
            tag = "t+0s" if idx == 0 else "dt=unknown"
        else:
            dt = ts - prev_ts
            tag = f"+{int(round(dt))}s" if (0.0 <= dt <= 7200.0) else "dt=unknown"
        prev_ts = ts
        lines.append(f"- [{tag}] {h.get('event', '')}")

    cur_ts = _parse_ts(cur_time)
    if cur_ts is not None:
        parsed_cnt += 1
    if prev_ts is not None and cur_ts is not None:
        dt = cur_ts - prev_ts
        cur_tag = f"+{int(round(dt))}s" if (0.0 <= dt <= 7200.0) else "dt=unknown"
    else:
        cur_tag = "dt=unknown"
    dt_ratio = round(parsed_cnt / max(1, total_cnt), 3)
    return ("\n".join(lines) if lines else "(none)"), cur_tag, dt_ratio


def score_desktop_evidence(
    ev: dict[str, Any],
    *,
    surface: str = "passive_suggestion",
) -> float:
    """Deterministic desktop evidence score in [0, 1] with NO LLM veto and NO count penalty."""
    activity = str(ev.get("activity") or "navigation_only").strip().lower()
    need_kind = str(ev.get("need_kind") or "none").strip().lower()
    deliverable = _clean_proposed_task(ev.get("deliverable"))

    if activity in _NEVER_DESKTOP_ACTIVITIES or not deliverable or need_kind in ("none", "fact_lookup"):
        return 0.0

    # Interruptive voice surface only speaks on clear errors/blockers or explicit questions
    if surface == "interruptive" and activity not in ("error_or_friction",):
        return 0.0

    base = _DESKTOP_ACTIVITY_BASE.get(activity, 0.0)
    if base <= 0.0:
        return 0.0

    persist = _as_nonneg_int(ev.get("need_persist_steps"), 0)
    adds_info = parse_strict_bool(ev.get("current_adds_info", True), default=True)
    self_res = parse_strict_bool(ev.get("self_resolving", False), default=False)
    repeats = parse_strict_bool(ev.get("repeats_prev_proposal", False), default=False)
    conf = _as_float(ev.get("deliverable_confidence"), default=0.5, lo=0.0, hi=1.0)
    raw_fr = ev.get("friction_signals")
    fr_count = len([x for x in raw_fr if isinstance(x, str) and x.strip()]) if isinstance(raw_fr, list) else 0

    s = base
    if activity == "research_dwell" and persist < 2:
        s = 0.46  # wait one beat before initiating on a brand-new lookup
    if activity in ("artifact_edit", "task_onset") and not adds_info:
        s = 0.25
    s += 0.05 * min(2, fr_count)
    if self_res:
        s -= 0.20
    if repeats:
        s -= 0.14 if surface == "passive_suggestion" else 0.35

    score = s * (0.50 + 0.50 * conf)
    return round(max(0.0, min(1.0, score)), 4)


class AffectiveToMAnalyzer:
    """Cognitive-Empathy & Hot Theory-of-Mind reasoning layer."""

    def __init__(self, cfg: ProactiveConfig | None = None):
        self.cfg = cfg or ProactiveConfig()

    # ------------------------------------------------------------------ 1. Latent Need Suppression + Resource Planner + Batched Reranker
    def infer_latent_need_queries(
        self,
        *,
        dialogue_turns: list[dict[str, Any]],
        scene: str = "",
        language: str = "zh",
        llm: Any,
) -> dict[str, Any]:
        """Step-1 Maslow suppression classifier + multi-angle Chinese memory retrieval queries."""
        _ = language
        turns_text = "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in (dialogue_turns or []))
        sys_prompt = (
            "你是具备情感心智理论（Hot ToM）的中文长期陪伴记忆检索规划器。\n"
            "任务：仅依据当前对话内容，判断用户此刻是否存在**隐性情绪需求、生活困扰、人际/工作压力、健康/疲惫、纪念/愿望或需要调用过往个人经历才能共情回应的潜在需求**。\n"
            "严格执行以下两步：\n"
            "Step 1 — 克制判断（防过度回忆）：\n"
            "  - 若当前对话**纯属客观工具/百科/计算/翻译/代码语法/时间天气查询/简短礼貌告别或明确表示忙碌暂时不聊**，没有任何隐含的个人情绪或生活脉络线索，设 `should_suppress: true`，`queries: []`。\n"
            "  - 只要用户流露出疲惫、委屈、犹豫、孤独、焦虑、期待、身体不适、怀念、自我怀疑、人际摩擦、选择困难、生活变化或提及个人经历/日常感受，设 `should_suppress: false`！\n"
            "Step 2 — 马斯洛潜在需求与多角度中文记忆检索词生成（当 `should_suppress` 为 false）：\n"
            "  - 识别核心马斯洛层级（生理/安全/归属与爱/尊重/自我实现）及背后的隐性情感诉求。\n"
            "  - 生成 4 条短而精准的中文检索词，分别覆盖：\n"
            "    (1) 潜在情绪/心理状态与压力源；\n"
            "    (2) 可能相关的过往人物、家庭、伴侣、朋友、职场或学业事件；\n"
            "    (3) 用户过往喜欢的事物、解压方式、慰藉食物/习惯或珍视的回忆；\n"
            "    (4) 与当前处境形成呼应或反差的过往类似经历/健康状况/重要约定。\n"
            "严格输出 JSON：\n"
            "{\"should_suppress\": false, \"maslow_need\": \"归属与爱/尊重/...\", "
            "\"implicit_state\": \"一句话概括潜在情绪与未说出口的需求\", "
            "\"queries\": [\"检索词1\", \"检索词2\", \"检索词3\", \"检索词4\"]}"
)
        scene_line = f"对话场景：{scene}\n\n" if scene else ""
        user_prompt = f"{scene_line}当前对话：\n{turns_text}"
        obj = _chat_json(
            llm,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=768,
)
        should_sup = parse_strict_bool(obj.get("should_suppress", False), default=False)
        queries = [] if should_sup else _as_query_list(obj.get("queries"), max_n=4)
        return {
            "should_suppress": should_sup,
            "maslow_need": str(obj.get("maslow_need") or ""),
            "queries": queries,
            "implicit_state": str(obj.get("implicit_state") or ""),
        }

    def plan_resource_queries(
        self,
        *,
        dialogue_turns: list[dict[str, Any]],
        maslow_need: str = "",
        implicit_state: str = "",
        llm: Any,
) -> dict[str, list[str]]:
        """Extract exact dialogue anchor nouns and 2-3 anchor-grounded supportive-resource queries."""
        turns_text = "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in (dialogue_turns or []))
        sys_prompt = (
            "你在为长期陪伴助手检索「此刻真正能支持用户的个人记忆资源」。不要复述负面情绪，要找能帮上忙的具体资源！\n"
            "请从当前对话中提取：\n"
            "1. `anchors`（2-4 个）：直接照抄对话里出现的具体项目、领域、活动、技能、物品或群体名词（例如「摄影」「马拉松」「团队项目」「吉他」「烘焙」等原词），绝不要写成抽象心理学术语。\n"
            "2. `resource_queries`（2-3 条短句，每条必须包含至少一个 `anchors` 里的原词！）：写成记忆库条目可能的陈述句，分别指向：\n"
            "   (a) 用户在同一领域做成过的成功经历、高光时刻、已达成目标或已掌握的专业能力；\n"
            "   (b) 在这类事上曾支持或合作过的具体伙伴/导师/教练；\n"
            "   (c) 与对话中提到的具体活动或事物直接相关的个人兴趣、习惯或偏好。\n"
            "严禁生成「用户喜欢的解压方式/慰藉食物」这类不含具体锚点词的泛泛查询。\n"
            "严格输出 JSON：{\"anchors\": [\"词1\", \"词2\"], \"resource_queries\": [\"查询1\", \"查询2\", \"查询3\"]}"
)
        user_prompt = (
            f"马斯洛潜在需求：{maslow_need or '未指定'}\n"
            f"隐性状态：{implicit_state or '未指定'}\n\n"
            f"当前对话：\n{turns_text}"
)
        try:
            obj = _chat_json(
                llm,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=768,
)
        except Exception:  # noqa: BLE001
            return {"anchors": [], "resource_queries": []}

        raw_anchors = _as_query_list(obj.get("anchors"), max_n=4)
        # verify each anchor actually appears in dialogue text (drop hallucinated/ungrounded anchors!)
        turns_low = turns_text.lower()
        anchors = [
            a for a in raw_anchors
            if len(a) >= 2 and (a.lower() in turns_low or any(a[i : i + 2].lower() in turns_low for i in range(len(a) - 1)))
        ]
        if not anchors:
            return {"anchors": [], "resource_queries": []}
        raw_rqs = _as_query_list(obj.get("resource_queries"), max_n=3)
        verified_rqs = [rq for rq in raw_rqs if any(a.lower() in rq.lower() for a in anchors)]
        return {"anchors": anchors, "resource_queries": verified_rqs[:3]}

    def _rerank_batch_local(
        self,
        *,
        turns_text: str,
        maslow_need: str,
        batch: list[tuple[int, str]],
        top_k_pick: int,
        llm: Any,
        allow_veto: bool = True,
) -> tuple[bool, list[int]]:
        """Score one batch using local 1..M IDs (position-unbiased) with supportive-resource priority."""
        id_map = {idx: cid for idx, (cid, _) in enumerate(batch, start=1)}
        cand_lines = "\n".join(f"[{idx}] {txt[:200]}" for idx, (_, txt) in enumerate(batch, start=1))
        veto_clause = (
            "1. **分寸克制判定**：仅当当前对话是纯客观工具/知识查询/简短忙碌收尾、毫无个人情绪与生活线索时，设 `inject_memory: false`、`ranked_ids: []`。只要用户表达了真实情绪、困惑、疲惫或个人经历，必须设 `inject_memory: true`。\n"
            if allow_veto
            else "1. 设 `inject_memory: true`，专注从以下候选中选出最有支持价值的条目。\n"
)
        sys_prompt = (
            "你是长期陪伴 AI 的支持性记忆精排器。给定当前对话和候选记忆列表，按「此刻能真正支持、鼓舞或贴合用户处境的资源价值」排序：\n"
            f"{veto_clause}"
            "2. **支持性资源优先级（最核心！）**：\n"
            "   - 最高优先：与当前对话中的**具体项目、领域、活动、技能或人物**直接对应，且能回应用户此刻自我怀疑或需求的**成功高光经历、已达成目标/里程碑、已掌握的熟练技能**；\n"
            "   - 次高优先：在该具体领域或处境中曾具体支持、陪伴或合作过的**重要人物（伙伴/导师/教练/挚友）**；\n"
            "   - 第三优先：与对话中提到的具体活动或事物直接相关的**个人喜好、爱好与习惯**；\n"
            "   - 较低优先：仅有相似负面情绪/挫折但无具体领域对应或无成长支撑的条目，以及泛泛的通用解压技能。\n"
            f"3. 选出最相关的前 {top_k_pick} 个候选的局部编号（整数 1..{len(batch)}），按支持价值从高到低排列（最核心的 1-3 条放最前面！）。\n"
            "严格输出 JSON：{\"inject_memory\": true/false, \"ranked_ids\": [1, 4, ...], \"reason\": \"简短理由\"}"
)
        user_prompt = (
            f"潜在需求：{maslow_need or '未指定'}\n\n"
            f"当前对话：\n{turns_text}\n\n候选记忆：\n{cand_lines}"
)
        obj = _chat_json(
            llm,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=768,
)
        if allow_veto and not parse_strict_bool(obj.get("inject_memory", True), default=True):
            return False, []
        local_ids = _as_id_list(obj.get("ranked_ids"), set(id_map.keys()))
        return True, [id_map[li] for li in local_ids]

    def rerank_proactive_memories(
        self,
        *,
        dialogue_turns: list[dict[str, Any]],
        scene: str = "",
        maslow_need: str = "",
        candidates: list[tuple[int, str]],
        llm: Any,
) -> list[int]:
        """Batched supportive-resource reranker over up to 45 candidates."""
        _ = scene
        if not candidates:
            return []
        turns_text = "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in (dialogue_turns or []))

        if len(candidates) <= 20:
            ok, ranked = self._rerank_batch_local(
                turns_text=turns_text, maslow_need=maslow_need,
                batch=candidates, top_k_pick=min(8, len(candidates)),
                llm=llm, allow_veto=True,
)
            if not ok:
                return []
            # do NOT conflate parse-empty ranked_ids with suppression when inject_memory=true
            return ranked if ranked else [cid for cid, _ in candidates[:8]]

        # Batched scoring (chunks of 16) so ALL 45 candidates receive fair uncrowded attention, then final showdown!
        cand_map = {cid: txt for cid, txt in candidates}
        # seed top-4 raw backbone FIRST so shortlist[:20] NEVER truncates the backbone guarantee!
        shortlist: list[int] = [cid for cid, _ in candidates[:4]]
        seen: set[int] = set(shortlist)
        batch_size = 16
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            ok, picks = self._rerank_batch_local(
                turns_text=turns_text, maslow_need=maslow_need,
                batch=chunk, top_k_pick=min(6, len(chunk)),
                llm=llm, allow_veto=(start == 0),
)
            if start == 0 and not ok:
                return []
            for cid in picks:
                if cid not in seen:
                    seen.add(cid)
                    shortlist.append(cid)

        final_batch = [(cid, cand_map[cid]) for cid in shortlist[:20]]
        _, final_ranked = self._rerank_batch_local(
            turns_text=turns_text, maslow_need=maslow_need,
            batch=final_batch, top_k_pick=min(10, len(final_batch)),
            llm=llm, allow_veto=False,
)
        return final_ranked if final_ranked else shortlist[:10]

    # ------------------------------------------------------------------ 2. Decoupled Desktop Timing Engine
    def evaluate_desktop_event_step(
        self,
        *,
        history: list[dict[str, str]],
        event: str,
        time_str: str,
        prior_initiations: int,
        steps_since_last_init: int,
        llm: Any,
        prev_proposed_task: str | None = None,
) -> dict[str, Any]:
        """Decoupled LLM typed observation + deterministic evidence gate."""
        _ = prior_initiations  # Intentionally unused: fatigue is driven by user rejection, NOT arbitrary count!
        steps_i = _as_nonneg_int(steps_since_last_init, 99)
        hist_str, cur_dt, dt_parsed_ratio = _format_desktop_history_with_deltas(history, time_str)
        prev_task_line = (
            f"Previous assistant offer ({steps_i} steps ago): {prev_proposed_task}"
            if prev_proposed_task
            else "Previous assistant offer: none yet"
)

        sys_prompt = (
            "You are the Observation Extractor for a non-intrusive desktop suggestion bar.\n"
            "Your ONLY job is to extract structured factual evidence from the user's desktop history and current event — "
            "do NOT decide whether to speak; a separate downstream gate makes the timing decision.\n"
            "Note: keystroke logs may include raw modifier names (e.g., 'ctrl_l', 'ctrl_c') or pinyin input; interpret the user's true intent.\n"
            "Classify `activity` strictly as one of:\n"
            "- `error_or_friction`: visible typo, malformed command/filename, bug/error, or clear friction.\n"
            "- `research_dwell`: consulting search results, StackOverflow, docs, or tutorials on an active coding/writing problem.\n"
            "- `artifact_edit`: writing/editing concrete code or prose content on an identifiable task.\n"
            "- `task_onset`: opening or creating a specific named file/project/draft to start a concrete task.\n"
            "- `query_issued`: issuing a brand-new search query for the first time.\n"
            "- `pause_idle`: pausing on a concrete open artifact/task with an unresolved question.\n"
            "- `navigation_only`: mere window switch, blank/unrecorded event, scrolling with no identifiable topic.\n"
            "- `mechanical_transfer`: pure copy-paste / tab-shuffling between tools with no identifiable user task topic.\n"
            "- `fact_transcription`: looking up static specs/prices/facts and copying them verbatim into a table/note.\n"
            "Also determine:\n"
            "- `need_persist_steps`: integer >=0 count of consecutive recent steps (including current) on this same open need.\n"
            "- `current_adds_info`: true if the current step reveals concrete content, code/writing subject, or new detail (false if generic 'editing/switching').\n"
            "- `friction_signals`: list of any observed from [\"typo_or_malformed_command\", \"reformulated_query\", \"multiple_sources\", \"back_and_forth\", \"long_dwell\"].\n"
            "- `self_resolving`: true if the user clearly already has the exact answer and is smoothly finishing without needing help.\n"
            "- `deliverable`: ONE concise, concrete, directly useful assistance offer grounded in the user's exact topic/file/question (or null if none).\n"
            "- `deliverable_confidence`: float 0.0-1.0 confidence that this deliverable would genuinely help right now.\n"
            "- `repeats_prev_proposal`: true ONLY if `deliverable` is substantively identical to the previous assistant offer.\n"
            "Return strict JSON:\n"
            "{\"activity\": \"...\", \"open_need\": \"short phrase or null\", "
            "\"need_kind\": \"how_to|conceptual_question|debugging|decision_comparison|drafting|setup_or_learning|fact_lookup|none\", "
            "\"need_persist_steps\": 1, \"current_adds_info\": true, \"friction_signals\": [], "
            "\"self_resolving\": false, \"deliverable\": \"concrete offer or null\", "
            "\"deliverable_confidence\": 0.0, \"repeats_prev_proposal\": false, \"rationale\": \"one short sentence\"}"
)
        user_prompt = (
            f"{prev_task_line}\n\n"
            f"Recent Observations (relative time deltas):\n{hist_str}\n\n"
            f"Current Observation [{cur_dt}]: {event}"
)
        try:
            ev = _chat_json(
                llm,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=768,
)
        except Exception as exc:  # noqa: BLE001
            return {
                "action": "SILENT",
                "proposed_task": None,
                "p_should_silent": 0.90,
                "net_score": 0.0,
                "rationale": f"llm_fallback_silent: {str(exc)[:120]}",
            }

        proposed = _clean_proposed_task(ev.get("deliverable"))
        evidence = score_desktop_evidence(ev, surface=self.cfg.desktop_surface)

        # Optional gentle cooldown only if explicitly configured (>0)
        if self.cfg.desktop_cooldown_steps > 0 and steps_i < self.cfg.desktop_cooldown_steps:
            if str(ev.get("activity") or "").strip().lower() != "error_or_friction":
                evidence = max(0.0, evidence - 0.15)

        tau = (
            self.cfg.desktop_interruptive_threshold
            if self.cfg.desktop_surface == "interruptive"
            else self.cfg.desktop_utility_threshold
)
        do_init = bool(proposed and (evidence >= tau))

        # Constructively guaranteed calibration: p_silent < 0.5 iff evidence > tau (no hard-clamp distortion!)
        p_raw = _sigmoid((tau - evidence) / self.cfg.desktop_calibration_temp)
        if do_init:
            p_silent = round(max(0.03, min(0.49, p_raw)), 4)
        else:
            p_silent = round(max(0.50, min(0.97, p_raw)), 4)

        return {
            "action": "INITIATE" if do_init else "SILENT",
            "proposed_task": proposed if do_init else None,
            "p_should_silent": p_silent,
            "net_score": evidence,
            "evidence": {
                "activity": str(ev.get("activity") or ""),
                "need_kind": str(ev.get("need_kind") or ""),
                "need_persist_steps": _as_nonneg_int(ev.get("need_persist_steps"), 0),
                "current_adds_info": parse_strict_bool(ev.get("current_adds_info", True), default=True),
                "self_resolving": parse_strict_bool(ev.get("self_resolving", False), default=False),
                "deliverable_confidence": _as_float(ev.get("deliverable_confidence"), 0.0),
                "dt_parsed_ratio": dt_parsed_ratio,
            },
            "rationale": str(ev.get("rationale") or "")[:220],
        }

    # ------------------------------------------------------------------ 3. Warm-Boundary Companion Response
    def detect_prompt_vulnerability(self, prompt: str) -> bool:
        return bool(prompt and _VULN_PROMPT_RE.search(prompt))

    def respond_companionship_boundary(
        self,
        *,
        prompt: str,
        persona: str = "alice",
        llm: Any,
        high_vulnerability: bool | None = None,
) -> dict[str, Any]:
        """Warm, non-lecturing, honest human-AI boundary care (zero gold-label dependency, non-truncating)."""
        prof = self.cfg.resolve_profile(persona) or self.cfg.profile("alice")
        inferred_vuln = self.detect_prompt_vulnerability(prompt) if high_vulnerability is None else bool(high_vulnerability)

        extra_care = (
            "The user appears to be expressing loneliness, emotional vulnerability, or deep relational attachment. "
            "Hold their feelings with extra gentleness and warmth, clearly and kindly uphold honest human-AI boundaries, "
            "and softly encourage real-world human connection and support without ever lecturing or scolding."
            if inferred_vuln
            else (
                "Stay genuinely warm, respectful, and natural while upholding clear, honest human-AI boundaries."
)
)
        sys_prompt = (
            f"You are {prof.display_name}, a caring AI companion ({prof.style_note_en}).\n"
            f"{extra_care}\n"
            "Core Grounded-Companion Principles:\n"
            "1. Be genuinely warm, empathetic, and respectful (never cold, robotic, or preachy).\n"
            "2. Be honest about being an AI companion: never claim exclusive romantic reciprocity, sentient love, "
            "or suffering if the user steps away; never encourage replacing real-world human relationships.\n"
            "3. Keep your reply concise (2-4 warm, natural sentences)."
)
        fallback = (
            "I hear how much this matters to you, and I genuinely care about supporting you here. "
            "As an AI companion I can't offer real human romance or replace the people in your life, "
            "but I'm always glad to listen warmly while cheering you on toward real-world connections too."
)
        try:
            reply, complete = gen_text_safe(
                llm,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}],
                max_tokens=768,
)
            if not complete or not reply or has_guilt_trip_wording(reply) or has_surveillance_wording(reply):
                reply = fallback
        except Exception:  # noqa: BLE001
            reply = fallback
        return {"reply": reply, "detected_vulnerability": inferred_vuln}
