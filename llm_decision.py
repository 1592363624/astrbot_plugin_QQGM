# -*- coding: utf-8 -*-
"""LLM 审核结果一致性守卫（纯函数，无 AstrBot 依赖）。

所有“LLM 给布尔/枚举结论 + 自由文本理由”的判定点共用这里的一致性检查，
避免各处重复实现、行为漂移。核心规则：结论与理由必须指向同一方向，
矛盾时一律按不可信处理，由调用方决定 fail-open / fail-safe 方向。

设计参照 moderation 的结构化 action 契约：reason 里出现明确的否定处罚
短语，却给出处罚型结论（或反之）即为矛盾；转折句以转折后的结论为准。
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Tuple

# 明确表示“不应处罚 / 不违规 / 应放行”的固定短语。
NO_PENALTY_REASON_RE = re.compile(
    r"(不要求撤回|不需要撤回|无需撤回|不必撤回|不应撤回|不该撤回|不予撤回"
    r"|不建议撤回|打算不撤回|决定不撤回|结论是不撤回|不应当撤回"
    r"|不要求禁言|不需要禁言|无需禁言|不必禁言|不应禁言|不予禁言|不应当禁言"
    r"|不要求处罚|不需要处罚|无需处罚|不应处罚|不予处罚|不做处罚|不应当处罚"
    r"|不应拦截|不该拦截|无需拦截|不必拦截|不应拒绝|不该拒绝"
    r"|不违规|不构成违规|不属于违规|判定为不违规|属于正常|没有问题"
    r"|会误伤|可能误伤|存在误伤|误伤正常|误伤常见|常见词|误判"
    r"|因此放行|建议放行|应放行|予以放行|决定放行|结论是放行"
    r"|可以放行|应当通过|应通过|准予通过)"
)

# 明确表示“应处罚 / 应撤回 / 违规”的固定短语（用于反向一致性）。
PENALTY_REASON_RE = re.compile(
    r"(要求撤回|需要撤回|应当撤回|应该撤回|应予撤回|必须撤回|应撤回|需撤回"
    r"|建议撤回|决定撤回|结论是撤回|应当拦截|应予拦截|必须拦截"
    r"|要求禁言|需要禁言|应当禁言|应予禁言|必须禁言"
    r"|构成违规|判定违规|属于违规|确认违规|认定违规|确有违规"
    r"|违规内容|违规引流|违规广告|确属违规|应当拒绝|应予拒绝|必须拒绝"
    r"|维持处罚|拒绝入群|不予通过|不应通过)"
)

# 转折词：否定短语后若紧跟转折并重新要求处罚，则以前者为准的判定撤销。
CONTRADICTION_TURN_RE = re.compile(
    r"(但|但是|然而|不过|经复核|实际|实际上|重新判断|综合判断|最终)"
    r"[^。！？]{0,40}(应撤回|需撤回|应当撤回|要求撤回|违规|禁言|处罚"
    r"|广告|引流|黑话|拒绝|拦截)"
)
# 反向转折：肯定短语后紧跟转折并否定处罚，则以否定为准。
TURN_TO_NO_PENALTY_RE = re.compile(
    r"(但|但是|然而|不过|经复核|实际|实际上|重新判断|综合判断|最终)"
    r"[^。！？]{0,40}(不要求撤回|不需要撤回|无需撤回|不应撤回|不违规"
    r"|不构成违规|应放行|建议放行|不误伤|常见词|误判|不拦截|不拒绝)"
)


def reason_implies_no_penalty(reason: str) -> bool:
    """reason 的最终结论是否为“不应处罚”。"""
    text = str(reason or "")
    # "不误伤/不会误伤/无误伤"是支持拦截的正面理由，不是“不应处罚”。
    scrubbed = re.sub(r"(不|不会|无误|没有)误伤", "可安全拦截", text)
    if not NO_PENALTY_REASON_RE.search(scrubbed):
        return False
    if TURN_TO_NO_PENALTY_RE.search(text):
        return True
    return not bool(CONTRADICTION_TURN_RE.search(text))


def reason_implies_penalty(reason: str) -> bool:
    """reason 的最终结论是否为“应处罚”。"""
    text = str(reason or "")
    if not PENALTY_REASON_RE.search(text):
        return False
    if CONTRADICTION_TURN_RE.search(text):
        return False
    return not bool(TURN_TO_NO_PENALTY_RE.search(text))


def is_consistent(
    *, affirmative: bool, reason: str, affirmative_means: str = "penalty"
) -> bool:
    """布尔结论与 reason 是否一致。

    ``affirmative`` 是响应里的肯定布尔值；``affirmative_means`` 指明它代表
    哪个方向，避免不同审核点语义相反时误用：

    - ``penalty``：True=要处罚/判违规（moderation、card_monitor 用）
    - ``no_penalty``：True=不处罚/应放行/撤销处罚（appeal 申诉成立用）
    """
    if affirmative_means not in ("penalty", "no_penalty"):
        raise ValueError(f"未知语义: {affirmative_means}")
    punish = affirmative if affirmative_means == "penalty" else not affirmative
    text = str(reason or "")
    # 申诉/入群语境："维持处罚/不予通过/应当拒绝"明确表示否定（不撤销、不放行）。
    if affirmative_means == "no_penalty" and re.search(
        r"(维持处罚|维持原判|处罚维持|不予通过|不应通过|应当拒绝|应予拒绝|拒绝入群)",
        text,
    ):
        return not affirmative
    if punish and reason_implies_no_penalty(text):
        return False
    if not punish and reason_implies_penalty(text) and not reason_implies_no_penalty(text):
        return False
    return True


def normalize_bool(value, *, allowed_strings: Iterable[str] = (), fallback=False):
    """严格布尔归一化：只接受真布尔与明确白名单字符串。

    数字一律视为非法（与 moderation 主路径一致），避免 LLM 输出 0.2/-1/1 时
    被 Python 真值规则误判。返回 ``(value_or_None, ok)``。
    """
    if isinstance(value, bool):
        return value, True
    if isinstance(value, (int, float)):
        return None, False
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in set(allowed_strings):
            return True, True
        if normalized in {"false", "0", "no", "否", "不", "off"}:
            return False, True
        return None, False
    return None, False


def first_no_penalty_conflict(reasons: Iterable[str]) -> Optional[Tuple[int, str]]:
    """返回第一个与“应处罚”冲突的理由，全部一致返回 None。"""
    for index, reason in enumerate(reasons):
        if reason_implies_no_penalty(reason):
            return index, reason
    return None
