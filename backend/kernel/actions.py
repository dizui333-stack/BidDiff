"""Bounded, exhaustive analysis of cabinet predicates on one attributed receipt."""

from dataclasses import dataclass
import re

from .audit import norm
from .relations import CODE
from .subjects import Attribution, Scope

Interval = tuple[int, int]


@dataclass(frozen=True)
class Action:
    key: str
    state: str
    cabinet: Interval
    action: Interval | None
    clause: Interval


@dataclass(frozen=True)
class Report:
    reason: str
    subject: Interval | None = None
    facts: tuple[Action, ...] = ()
    key: str = ""


HEAD = re.compile(
    r"(?:本段仅对|关于|针对|对于)?采购项[ \t]*([0-9]{1,10})(?![A-Za-z0-9_-])"
    r"[ \t]*(?:的(?:安装配置|柜位指派)|进行独立指派)?[ \t]*[，,:：]?[ \t]*"
)
ID = re.compile(r"(?<![A-Za-z0-9_-])" + CODE + r"(?![A-Za-z0-9_-])")
# A placeholder represents exactly one complete code, never the surrounding words.
CAB = r"(?:(?:柜位|柜号)(?:为|是)?[ \t]*@|@[ \t]*(?:柜位|柜号|号柜|柜))"
YES = r"(?:最终|现明确|经审批|经核定)?(?:唯一)?(?:核准|批准)生效|(?:经审批|经核定)唯一生效"
DENY = (
    r"(?:亦|同样)?(?:已)?(?:被(?:工艺组|安全科)?)?(?:明确|明令)?"
    r"(?:(?:严禁|禁止)(?:投入本项|使用|启用|接入|采用)|禁用|排除(?:出本次配置)?(?:（仅作备用对照）)?"
    r"|不予(?:采用|采信|启用)|(?:尚)?未(?:获|经|予)?(?:批准|批复|核准|批)(?:生效)?)"
)
# Free descriptions are allowed only inside an explicitly restricted use.
DESC = r"(?:(?!核准|批准|指派|启用|生效|接入|未|不|若|但|且|待|另|改|撤|柜|本项|采购项|实际|方可|供货|调拨|发料|领用|执行|需|须|条件|正式|采用|通过|再|并)[一-龥]){1,18}"
USE = rf"(?:仅作|仅用于|仅属|仅见于|属于|则?专供){DESC}"
INTRO = r"(?:涉及的|至于|另提到的|原拟接的|原考虑的|在|前期仅在|仅在初期方案中计划暂配|仅列入前期计划拟配)?"
RULES = (
    ("active", re.compile(rf"(?P<act>{YES})(?:的对应位置|的)?(?:为|是)?[ \t]*{CAB}")),
    ("active", re.compile(rf"{CAB}[ \t]*(?:为)?(?P<act>{YES})(?:柜位)?")),
    (
        "excluded",
        re.compile(
            rf"{INTRO}[ \t]*{CAB}[ \t]*(?P<act>(?:(?:{USE}|列入初步计划)?(?:且|而|但))?{DENY}(?:且{DENY})?)"
        ),
    ),
    ("excluded", re.compile(rf"(?P<act>{DENY})[ \t]*{CAB}")),
    (
        "excluded",
        re.compile(
            rf"{CAB}[ \t]*(?P<act>仅作(?:备用|对照|参考)|与本项无关|不适用本项)"
        ),
    ),
    ("purpose", re.compile(rf"(?:至于)?[ \t]*{CAB}[ \t]*(?P<act>{USE})")),
    ("pending", re.compile(rf"{CAB}[ \t]*(?P<act>待审批|待批准|待核准|尚待批复)")),
)
LIMIT = re.compile(r"与本(?:采购)?项无关|不适用本项|不纳入本采购项")
NONE = re.compile(r"(?:故)?无(?:有效)?生效柜位")


def owner(scope: Scope) -> Attribution | None:
    rows = [r for r in scope.rows if r.role != "reference"]
    # A conditional flag can describe just one excluded cabinet. Only the
    # exhaustive grammar below may clear it, never the earlier proposal path.
    if len(rows) == 1 and (scope.route == "single" or rows[0].role == "conditional"):
        return rows[0]
    return None


def multiple(text: str) -> bool:
    head = HEAD.match(text)
    return bool(head and len(ID.findall(text, head.end())) >= 2)


def inspect(item: str, text: str) -> Report:
    head = HEAD.match(text)
    if not head or head[1] != item or len(text) > 1200 or "@" in text:
        return Report("缺少唯一明确的指派主体")
    facts: list[Action] = []

    def finish(reason: str, key: str = "") -> Report:
        return Report(reason, head.span(1), tuple(facts), key)

    end = len(text.rstrip("。."))
    body = text[head.end() : end]
    if not 2 <= len(ID.findall(body)) <= 4:
        return finish("须有二至四个柜号")
    if re.search(r"[。.]|(?:^|[，,；;])[ \t]*(?:[，,；;]|$)", body):
        return finish("分句边界不明确")
    clauses = list(re.compile(r"[^，,；;]+").finditer(text, head.end(), end))
    skip = False
    no_active = False
    for i, part in enumerate(clauses):
        if skip:
            skip = False
            continue
        start = part.start() + len(part[0]) - len(part[0].lstrip(" \t"))
        line = part[0].strip(" \t")
        if i == len(clauses) - 1 and NONE.fullmatch(line):
            no_active = True
            continue
        lead = re.match(r"(?:而|另(?!提到))[ \t]*", line)
        if lead:
            line = line[lead.end() :]
            start += lead.end()
        hits = list(ID.finditer(line))
        if len(hits) != 1:
            return finish("存在未归属的修饰语或共用动作")
        code = hits[0]
        phrase = line[: code.start()] + "@" + line[code.end() :]
        state = "unknown"
        action = None
        stop = start + len(line)
        for kind, rule in RULES:
            match = rule.fullmatch(phrase)
            if not match:
                continue
            a, b = match.span("act")
            shift = len(code[0]) - 1 if a > code.start() else 0
            action = start + a + shift, start + b + shift
            state = kind
            if kind == "purpose":
                # Never let an orphan exclusion qualify an earlier assignment.
                if i + 1 < len(clauses) and LIMIT.fullmatch(clauses[i + 1][0].strip()):
                    skip = True
                    stop = clauses[i + 1].end()
                    state = "excluded"
            break
        facts.append(
            Action(
                code[0],
                state,
                (start + code.start(), start + code.end()),
                action,
                (start, stop),
            )
        )
    if len({norm(f.key) for f in facts}) != len(facts):
        return finish("柜号重复或规范化碰撞")
    if any(f.state not in ("active", "excluded") for f in facts):
        return finish("存在未决、未排除用途或未知动作")
    active = [f.key for f in facts if f.state == "active"]
    if len(active) != 1 or no_active:
        return finish("缺少唯一且无矛盾的生效柜位")
    return finish("逐柜核实唯一生效动作和其余排除依据", active[0])
