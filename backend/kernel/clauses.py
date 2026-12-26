"""Offline clause search. Ranking proposes candidates, never establishes a finding."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import Counter
from math import log
import re
from typing import Any, Sequence
from unicodedata import normalize

# Domain terms, not case IDs, labels or clause destinations.
WORDS = {
    "紧急": "应急",
    "补给": "补货",
    "扫描件": "影像",
    "移交": "交付",
    "归还": "返还",
    "正本": "原件",
    "送交": "交付",
    "数码副本": "影像",
    "投标截止": "截止",
    "截止日期": "截止",
    "投标结束": "截止",
    "更改": "调整",
    "变更": "调整",
    "旧要求": "原要求",
    "新增": "增加",
}


def canonical(text: str, expand: bool = True) -> str:
    value = re.sub(r"\s+", "", normalize("NFKC", text)).casefold()
    if expand:
        for source, target in WORDS.items():
            value = value.replace(source, target)
        value = value.replace("返还原件", "原件返还")
    return value


def tokens(text: str, expand: bool) -> Counter[str]:
    terms = re.findall(r"[a-z0-9_-]+|[\u4e00-\u9fff]", canonical(text, expand))
    return Counter(terms + [a + b for a, b in zip(terms, terms[1:])])


def rank(
    query: str, texts: Sequence[str], expand: bool = True
) -> list[tuple[int, float]]:
    """BM25 with deterministic source-order tie breaks."""
    bag = tokens(query, expand)
    docs = [tokens(t, expand) for t in texts]
    avg = sum(x.total() for x in docs) / max(len(docs), 1) or 1
    df = Counter(word for d in docs for word in d)
    result = []
    for i, d in enumerate(docs):
        k = 1.2 * (0.25 + 0.75 * d.total() / avg)
        weight = sum(
            log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5)) * d[w] * 2.2 / (k + d[w])
            for w in bag
            if w in d
        )
        if weight:
            result.append((i, round(weight, 5)))
    return sorted(result, key=lambda x: (-x[1], x[0]))


@dataclass(frozen=True)
class Passage:
    row: int
    title: str
    text: str


@dataclass(frozen=True)
class Page:
    key: str
    total: int
    hits: tuple[Passage, ...]


class ClauseIndex:
    def __init__(self, lines: Sequence[Sequence[str]]):
        self.spans = tuple(
            Passage(i, title, text) for i, (title, text) in enumerate(lines, 1)
        )

    def search(self, query: str, expand: bool, limit: int) -> Page:
        key = canonical(query, expand)
        # Exact scope must include every duplicate, independent of relevance ranking.
        hits = [p for p in self.spans if canonical(p.title, expand) == key]
        return Page(key, len(hits), tuple(hits[:limit]))


# A closed grammar for deadlines in calendar days. Unknown qualifiers require review.
LINK = re.compile(r"(?:留存时间)?按《([^《》]+)》执行。")
MINIMUM = re.compile(
    r"(?:至少留存|留存时间不得少于|保存期限不少于)([1-9][0-9]{0,3})天。"
)
RETENTION = re.compile(r"留存|保存|保留|存档|保管")
DAYS = re.compile(
    r"(?:接通知后须在|包装回收期限为|到货最迟不得超过|常规订单须在|验收后交付期限为|电子文件须在|原件最迟不得超过|办理期限为|出具证明须在|作业期限为|期限为)([1-9][0-9]{0,3})天(?:内送达|内移交|内完成)?。(?:([^。；;]+?)另见《([^《》]+)》。(?:其余按本条执行。)?)?"
)
CONTEXTS = (frozenset(("偏远站点", "中心站点")), frozenset(("加急件", "常规件")))


def interpret(page: Page, context: str) -> tuple[str, str]:
    """Only an already returned page is available here."""
    if page.total != len(page.hits):
        return "budget", "命中未全部读取"
    if not page.hits:
        return "missing", "授权范围内无对应标题"
    if len(page.hits) > 1:
        if len({p.text.strip() for p in page.hits}) == 1:
            return "duplicate", "发现重复条款，需确认唯一性"
        return "ambiguous", "同名条款内容不同，需确认适用版本"
    text = re.sub(r"\s+", "", page.hits[0].text).replace("；其余", "。其余")
    direct = LINK.fullmatch(text)
    if direct:
        return "follow", direct[1]
    if minimum := MINIMUM.fullmatch(text):
        return "minimum", minimum[1]
    match = DAYS.fullmatch(text)
    if not match:
        return "review", "条件、单位或措辞超出可核验范围"
    days, condition, target = match.groups()
    if condition:
        if not any({context, condition} <= group for group in CONTEXTS):
            return "review", "未确认例外是否适用"
        if context == condition:
            return "follow", target
    return "days", days


def investigate_terms(
    lines: Sequence[Sequence[str]],
    topic: str,
    context: str,
    days: int,
    *,
    expand: bool = True,
    follow: bool = True,
    budget: int = 5,
    limit: int = 8,
) -> dict[str, Any]:
    question = topic.strip()
    match = re.fullmatch(
        r"(.+?)(?:需要几天|要多久|期限是多少|多少天|最晚何时送达)[?？]?", question
    )
    if match:
        topic = match[1]
        if context and topic.startswith(context):
            topic = topic[len(context) :].removeprefix("的")
    is_question = bool(
        match or re.search(r"[?？]|何时|多久|几天|多少天|能否|是否", question)
    )
    retention = False
    index = ClauseIndex(lines)
    seen = set()
    trail: list[dict[str, Any]] = []

    def stop(state: str, reason: str) -> dict[str, Any]:
        return dict(
            state=state,
            reason=reason,
            trail=trail,
            proof=[hit["row"] for step in trail for hit in step["hits"]],
        )

    for _ in range(budget):
        key = canonical(topic, expand)
        if key in seen:
            return stop("cycle", "条款互相转引，需人工核实")
        seen.add(key)
        page = index.search(topic, expand, limit)
        action, value = interpret(page, context)
        if len(page.hits) == 1:
            hit = page.hits[0]
            retention |= bool(
                RETENTION.search(re.sub(r"\s+", "", hit.title + hit.text))
            )
        if action == "days" and retention:
            action, value = "review", "留存条款未明确最低时长，不能按交付上限核验"
        if action == "missing" and not trail and is_question:
            action, value = "review", "问句未能绑定唯一主题，请核实问法和适用条件"
        trail.append(
            dict(
                query=topic,
                normalized=key,
                hits=[asdict(x) for x in page.hits],
                total=page.total,
                action=action,
                value=value,
            )
        )
        if action == "follow":
            if not follow:
                return stop("review", "单次检索不展开转引")
            topic = value
        elif action == "minimum":
            return stop(
                "consistent" if days >= int(value) else "inconsistent",
                f"承诺 {days} 天，适用下限 {value} 天",
            )
        elif action == "days":
            return stop(
                "consistent" if days <= int(value) else "inconsistent",
                f"承诺 {days} 天，适用上限 {value} 天",
            )
        else:
            return stop(action, value)
    return stop("budget", "查询步数耗尽")
