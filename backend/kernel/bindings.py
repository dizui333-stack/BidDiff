"""V3.4 experimental binding checks on original, scoped technical evidence."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from .audit import norm
from . import actions, columns, chains, conflicts, subjects
from .relations import (
    CODE,
    Evidence,
    Fact,
    Mapping,
    UNKNOWN,
    interpret,
    probe,
    table,
    resolve,
)
from .proposals import MAX_BYTES, certify
from .positions import TOKEN, Ranges, parts, reconstruct
from .scoped import _unique


@dataclass(frozen=True)
class Policy:
    scope: bool = True
    headers: bool = True
    changes: bool = True
    conflicts: bool = True
    positioned: bool = False
    columns: bool = False
    chain: bool = False
    conflict: bool = False
    subjects: bool = False
    actions: bool = False
    joint: bool = False
    event_graph: bool = False
    guarded: bool = False


@dataclass(frozen=True)
class Plan:
    policy: Policy
    reply: str | None = None


@dataclass(frozen=True)
class Mark:
    row: int
    role: str
    start: int
    end: int


@dataclass(frozen=True)
class Assessment:
    mapping: Mapping
    code: str
    marks: tuple[Mark, ...] = ()
    columns: tuple[columns.Column, ...] = ()
    chain: chains.Chain | None = None
    conflict: conflicts.Report | None = None
    actions: actions.Report | None = None


# Captures are offsets in the original text. Only consume a distractor when
# it explicitly excludes a different cabinet or defines its unrelated use.
TITLE = r"(?:[\u4e00-\u9fff]{0,12}(?:说明|记录|备忘|通知|核查意见|意见|复核|核定|确认|反馈|通报|确认函|会签|单)[：:，,])?"
RISK = re.compile(
    r"不|未|拟|若|待|临时|暂|仅|除非|预案|撤|废|失效|取消|历史|原定|原计划|过期|示例|样例|曾|草案|严禁|禁止|避免|条件|备选|尚|建议|假设|可能|方可|方能|忽略|不得|无效|视情况|变更|改由|已改|备查|备用|审批|通过|应否|须经|试用|计划|假如|如果|假定|否认|请勿|拒绝|停用|之后|以前|限于|待定"
)
# Also constrain V3.2's broader free-text object before trusting a rule hit.
# In particular, a noun must not absorb a modal verb just before 由/按.
MODIFIER = re.compile(
    r"非|难以|莫|视.{0,16}(?:情况|结果|再|决定)|合格|验收|复验|签字|批准后|批复|核准后"
    r"|(?:才|方|之后|以后|经同意|决定后|准予|视情|后再)(?:由|按|从|依|归|自)"
    r"|可|允许|酌情|或|能否|能由|应当|如|优先|推荐|改为|但|例外|除外|勿|无意|无需由|无须由"
    r"|假|否决|批准后|获准|合格后|视情况|需先|须先|先行|暂缓|通过后|需经|须经|禁止|避免"
    r"|(?<!所)(?:需|须)(?:由|从|按|依|自|归)|视.*而定|再由|后由|则由|酌定|有权|选择|考虑"
)
REVISION = re.compile(r"撤销|作废|废止|变更|改由|改接|改至|取消|替代|取代|替换")


def _uncertain(text: str) -> bool:
    compact = norm(text)
    return bool(RISK.search(compact) or MODIFIER.search(compact))


NOUN = r"[\u4e00-\u9fff]{1,16}?"
OBJ = rf"(?:(?:所需|所涉|所列|所属|对应|的){NOUN})?"
ROUTE = r"(?:实际|统一|悉数|全部|一律|概|均|直接|应|现明确|统一改)?(?:着落于|归于|归|依照|依|由|从|按|自)"
VERB = r"(?:项下|径行|直接|统一|办理|集中|组织|安排|启动|建账)?(?:核拨发料|核拨|支取|配发|领取|领用|领料出库|领料流转|出库装配|出库|供货|发放|发料|发运|调拨流程|调拨|调配)"
TAIL = r"(?:[，,](?:余者免议|无须另行请示|无需另行请示|无须转仓|无须复议|按后续规则流转))?[。.]?"
CAB = rf"(?:柜位|柜号)[ \t]*(?P<target>{CODE})[ \t]*"
POSTCAB = rf"(?P<target_post>{CODE})[ \t]*(?:柜位|柜号)[ \t]*"
OTHER = rf"(?:柜位|柜号)[ \t]*(?P<other>{CODE})[ \t]*"


def _marks(i: int, match: re.Match[str]) -> tuple[Mark, ...]:
    return tuple(Mark(i, k, *match.span(k)) for k, v in match.groupdict().items() if v)


def _binding(item: str, text: str, i: int) -> tuple[Fact, tuple[Mark, ...]]:
    if len(text) > 1200 or text.count("采购项") != 1:
        return UNKNOWN, ()
    who = rf"采购项[ \t]*(?P<item>{re.escape(item)})(?![A-Za-z0-9_-])[ \t]*"
    act = rf"(?P<action>{VERB})"
    lead = (
        TITLE
        + r"(?:兹核定|经核定[，,]?|兹审定|经确认[，,]?|凡|现核准|兹确认|经批准[，,]?|经[\u4e00-\u9fff]{1,10}会签[，,])?"
    )
    use = rf"{who}{OBJ}[，,]?{ROUTE}{CAB}{act}"
    side = (
        rf"{OTHER}(?:(?P<qualifier>仅存放){NOUN}|留作{NOUN}专用|专供{NOUN}周转)[，,；;]"
    )
    # Distinct branches keep named groups unique and preserve exact offsets.
    patterns = [
        use,
        rf"{who}{OBJ}[，,]?{ROUTE}[ \t]*{POSTCAB}{act}",
        rf"{POSTCAB}(?:承接|负责)[ \t]*{who}的?{act}",
        rf"(?:由)?{CAB}(?:承接|负责)[ \t]*{who}(?:所需|全部|所列)?{NOUN}的(?P<action>(?:起始|直接)(?:领用|出库|发运|调拨|供货))",
        rf"(?:由)?{POSTCAB}(?:承接|负责)[ \t]*{who}(?:所需|全部|所列)?{NOUN}的(?P<action>(?:起始|直接)(?:领用|出库|发运|调拨|供货))",
        side + use,
    ]
    for branch in (
        rf"(?P<qualifier>不从){OTHER}调拨",
        rf"(?P<qualifier>不适用){OTHER}",
        rf"(?P<qualifier>(?:现)?已排除){OTHER}",
    ):
        patterns.append(rf"{who}{branch}[，,；;](?:所有{NOUN})?{ROUTE}{CAB}{act}")
    for pattern in patterns:
        m = re.fullmatch(lead + pattern + TAIL, text)
        if not m:
            continue
        old = m.groupdict().get("other")
        target = m.groupdict().get("target") or m.groupdict().get("target_post")
        if not target:
            continue
        if old and norm(old) == norm(target):
            continue
        # Mask just the matched predicate, never matching words elsewhere.
        clean = text
        if m.groupdict().get("qualifier"):
            a, b = m.span("qualifier")
            clean = text[:a] + text[b:]
        if _uncertain(clean):
            continue
        if len(TOKEN.findall(text)) != 1 + int(bool(old)):
            continue
        return Fact("assign", target), _marks(i, m)
    return UNKNOWN, ()


def _revision(item: str, text: str, i: int) -> tuple[Fact, tuple[Mark, ...]]:
    # Require both a revocation and a replacement. An unrecognized or
    # conditional change cannot establish a current assignment.
    if len(text) > 1200 or re.search(
        r"未|尚|待|不|若|禁止|仅|可能|拟撤|拟改|暂|条件|建议|草案|预案|历史|原计划|审批|假设|通过|请勿|停用|取消|无效|过期|拒绝|否决|否认|勿|严禁|避免|失效|示例|样例|原定|计划|提议|疑问",
        text,
    ):
        return UNKNOWN, ()
    if MODIFIER.search(text) or "拟" in text.replace("拟定的柜位", ""):
        return UNKNOWN, ()
    who = rf"采购项[ \t]*(?P<item>{re.escape(item)})(?![A-Za-z0-9_-])[ \t]*"
    prefix = r"(?:(?:变更|调整|撤销|补充)?(?:确认函|通知单|通报|通知|意见)[：:])?"
    reference = (
        r"(?:此前表格|设备配置表|物资排程记录|备料清册|分拣耗材备货单|原表|原清单)"
    )
    origin = rf"(?:关于)?{who}[，,]?(?:{reference}中所列|此前配货表所列|指定的|安排的|对应|占用|原)?"
    old = OTHER + r"(?:之安排|安排|的既有安排|的安排|方案)?"
    end = rf"[，,；;](?:(?:现)?经[\u4e00-\u9fff]{{1,10}}(?:组|班|处|部|科|室|单位|委员会)(?:重新核定|重新审定|审定)[，,]?)?(?:该项)?(?:现)?(?:统一)?(?P<action>改由|改接|改至){CAB}(?:承接供货|供货|备料|出库|办理领用|组织出库|直接供货)?[。.]?"
    for part in (
        rf"(?:{reference}中为)?{origin}{old}(?:业已|已)?(?:撤销作废|撤销|作废|废止)",
        rf"(?:现|兹)?撤销(?:{reference}中为?)?{who}(?:指定的|拟定的|对应|占用)?{old}",
    ):
        m = re.fullmatch(prefix + part + end, text)
        if (
            m
            and norm(m["other"]) != norm(m["target"])
            and text.count("采购项") == 1
            and len(TOKEN.findall(text)) == 2
        ):
            return Fact("replace", m["target"], m["other"]), _marks(i, m)
    return UNKNOWN, ()


def _chain_step(item: str, e: Evidence, i: int) -> chains.Step:
    step = chains.parse(item, e)
    if step.kind != "unknown" or e.header or columns.SEP.search(e.span.text):
        return step
    # Preserve the verified prefix-cabinet forms from earlier experiments.
    fact, marks = _revision(item, e.span.text, i)
    if not fact.old:
        return step
    ranges = {m.role: (m.start, m.end) for m in marks}
    revoke = list(
        re.finditer(r"撤销作废|撤销|作废|废止", e.span.text[: ranges["action"][0]])
    )
    if len(revoke) != 1:
        return step
    ranges["revoke"] = revoke[0].span()
    ranges["old"] = ranges.pop("other")
    return chains.Step("replace", fact.target, fact.old, ranges)


def _positioned(item: str, text: str, cabinet: str) -> tuple[str, Ranges]:
    # Older closed forms also require an exact span proof in this mode.
    fact, marks = _binding(item, text, 0)
    if fact == UNKNOWN:
        return reconstruct(text, item, cabinet)
    if fact.target != cabinet:
        return "mismatch", {}
    spans = {
        m.role.removesuffix("_post"): (m.start, m.end)
        for m in marks
        if m.role != "qualifier"
    }
    for part in parts(text):
        if part.contains(spans["target"]):
            spans["clause"] = (part.start, part.end)
        elif "other" in spans and part.contains(spans["other"]):
            spans["exclusion"] = (part.start, part.end)
    return "accepted", spans


def _exact_ranges(raw: object, spans: Ranges) -> bool:
    return (
        isinstance(raw, dict)
        and raw.keys() == spans.keys()
        and all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(i) is int for i in pair)
            and tuple(pair) == spans[name]
            for name, pair in raw.items()
        )
    )


def _proposal(item: str, ev: tuple[Evidence, ...], plan: Plan) -> Assessment:
    spans = tuple(e.span for e in ev)

    def reject(code: str, why: str) -> Assessment:
        return Assessment(Mapping("review", why, spans), code)

    if (
        len(ev) != 1
        or ev[0].header
        or ev[0].span.role != "tech"
        or re.search(r"[|｜]", ev[0].span.text)
    ):
        return reject("scope", "只允许对单段技术响应提出柜号")
    req = probe(item, ev)
    if (
        len(json.dumps(req, ensure_ascii=False).encode()) > MAX_BYTES
        or not plan.reply
        or len(plan.reply.encode()) > 1024
    ):
        return reject("budget", "请求或答复超过预算")
    try:
        reply = json.loads(plan.reply, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return reject("format", "答复无法解析")
    if plan.policy.positioned:
        if not plan.policy.scope or not isinstance(reply, dict) or "spans" not in reply:
            return reject("format", "位置提议必须包含原文区间并启用范围核验")
        supplied = reply.pop("spans")
        if not isinstance(supplied, dict):
            return reject("format", "原文区间应按角色提供")
    prior = certify(item, ev, reply)
    if prior.code not in ("accepted", "revision", "conditional", "unproven", "anchor"):
        return reject(prior.code, prior.reason)
    if plan.policy.positioned:
        text = (
            subjects.attribute(item, ev[0]).body()
            if plan.policy.subjects
            else spans[0].text
        )
        code, ranges = _positioned(item, text, reply["cabinet"])
        if code != "accepted":
            reasons = {
                "entity": "缺少唯一采购项或回指对象不同",
                "mismatch": "提议柜号与原文有效指派不符",
                "anchor": "没有找到完整柜号",
                "multiple": "存在重复柜号或未排除的其他指派",
                "inactive": "有未解决的条件、否定或时效限制",
                "unproven": "无法证实动作或解释全部分句",
            }
            return reject(code, reasons[code])
        if not _exact_ranges(supplied, ranges):
            return reject("offset", "提议区间与回执独立复核结果不同")
        evidence = tuple(Mark(0, k, *v) for k, v in ranges.items())
        mapping = Mapping(
            "bound", "已逐段核对原文位置和生效指派", spans, reply["cabinet"]
        )
        return Assessment(mapping, "accepted", evidence)
    if not plan.policy.scope:
        if prior.claim:
            return Assessment(
                Mapping("bound", prior.reason, spans, prior.claim.cabinet), "accepted"
            )
        return reject(prior.code, prior.reason)
    fact, marks = _binding(item, spans[0].text, 0)
    if fact == UNKNOWN:
        return reject(
            "unproven", "整段缺少可验证的生效指派，保留条件、时效或未知修饰语"
        )
    if fact.target != reply["cabinet"]:
        return reject("mismatch", "提议没有指向生效分句中的完整柜号")
    why = (
        "排除其他柜位的用途或否定范围后，确认本项指派"
        if any(m.role == "other" for m in marks)
        else "采购项、有效柜位与领用动作在同一指派中"
    )
    return Assessment(Mapping("bound", why, spans, fact.target), "accepted", marks)


def assess(item: str, ev: tuple[Evidence, ...], plan: Plan) -> Assessment:
    """Rebuild the decision from read receipts, ignoring any external verdict."""
    spans = tuple(e.span for e in ev)
    p = plan.policy
    marks: list[Mark] = []

    def stop(reason: str) -> Assessment:
        return Assessment(Mapping("review", reason, spans), "review", tuple(marks))

    if (
        not re.fullmatch(r"[0-9]{1,10}", item)
        or not ev
        or any(s.role != "tech" or len(s.text) > 1200 for s in spans)
    ):
        return stop("当前技术证据缺失或超出范围")
    if p.event_graph or p.guarded:
        from .rule_proposer import RuleProposer
        from .graph import solve

        if p.guarded and p == Policy(guarded=True):
            from .events import from_json
            from .guard import check

            try:
                proposal = (
                    from_json(plan.reply)
                    if plan.reply is not None
                    else RuleProposer().propose(item, ev)
                )
            except (ValueError, RecursionError):
                return stop("事件图格式无效")
            verdict = check(item, ev, proposal)
            if not verdict.accepted:
                return Assessment(
                    Mapping("review", verdict.reason, spans), verdict.code
                )
            assert verdict.graph is not None
            proposal = verdict.graph
        elif p != Policy(event_graph=True) or plan.reply is not None:
            return stop("独立事件图不接受其他策略结论")
        else:
            proposal = RuleProposer().propose(item, ev)
        covered = {n.row for n in proposal.nodes} | {e.row for e in proposal.edges}
        if covered != set(range(len(ev))):
            return Assessment(
                Mapping("review", "存在未解析技术行", spans), "unresolved"
            )
        solution = solve(proposal)
        sources = tuple(spans[i] for i in solution.evidence_rows) or spans
        state = {"bound": "bound", "conflict": "ambiguous"}.get(solution.code, "review")
        return Assessment(
            Mapping(state, solution.reason, sources, solution.target), solution.code
        )
    if p.actions:
        if (
            not p.subjects
            or not p.scope
            or p.positioned
            or p.columns
            or p.chain
            or p.conflict
            or plan.reply is not None
        ):
            return stop("逐柜动作须独立核验原文")
        owner = actions.owner(subjects.inspect(item, ev))
        if owner is None:
            return stop("逐柜动作须有单段明确主体")
        analysis = actions.inspect(item, owner.body())
        mapping = Mapping(
            "bound" if analysis.key else "review",
            analysis.reason,
            (owner.source.span,),
            analysis.key,
        )
        return Assessment(
            mapping, "actions" if analysis.key else "review", actions=analysis
        )
    if p.joint:
        if (
            p.positioned
            or p.columns
            or p.chain
            or p.conflict
            or p.actions
            or plan.reply is not None
        ):
            return stop("表头、列角色与审批状态须独立核验")
        candidates = [e for e in ev if e.header is not None]
        if len(candidates) != 1:
            return stop("须有唯一带同表表头的技术行")
        result = columns.inspect_row(item, candidates[0], joint=True)
        mapping = Mapping(
            "bound" if result.key and result.code == "table" else "review",
            result.reason,
            (candidates[0].span,),
            result.key if result.code == "table" else "",
        )
        return Assessment(
            mapping, "joint" if mapping.key else result.code, columns=result.columns
        )
    if p.subjects:
        scope = subjects.inspect(item, ev)
        if any(r.role == "conditional" for r in scope.rows):
            return stop("指派条件未决")
        if scope.route == "unresolved":
            return stop("主体不明或仅有旁引，保留全部技术行")
        ev = scope.selected
        spans = tuple(e.span for e in ev)
        if (
            any(r.aside and r.role == "subject" for r in scope.rows)
            and not p.positioned
        ):
            return stop("包含跨项旁引的主体行须独立核验分句位置")
    if p.conflict:
        if p.positioned or p.columns or p.chain:
            return stop("冲突核验须独立运行")
        report = conflicts.inspect(item, ev, enabled=p.conflicts)
        if report.code == "conflict":
            mapping = Mapping("ambiguous", report.reason, report.sources)
        else:
            mapping = Mapping("review", report.reason, spans)
        return Assessment(mapping, report.code, conflict=report)
    if p.chain:
        if (
            not p.changes
            or not p.headers
            or p.columns
            or p.positioned
            or plan.reply is not None
            or len({s.doc for s in spans}) != 1
            or len({s.idx for s in spans}) != len(spans)
        ):
            return stop("变更核验要求同一技术附件中的独立记录，不允许外部指定柜号")
        chain = chains.resolve(tuple(_chain_step(item, e, i) for i, e in enumerate(ev)))
        if chain.code == "change":
            last = chain.path[-1]
            mapping = Mapping(
                "bound", chain.reason, (spans[last],), chain.steps[last].target
            )
        else:
            mapping = Mapping("review", chain.reason, spans)
        return Assessment(mapping, chain.code, chain=chain)
    if p.columns:
        if not p.headers or p.positioned:
            return stop("列核验须独立启用表头检查")
        result = columns.check(item, ev, plan.reply)
        mapping = Mapping(
            "bound" if result.key else "review", result.reason, spans, result.key
        )
        return Assessment(mapping, result.code, columns=result.columns)
    if plan.reply is not None:
        return _proposal(item, ev, plan)
    if p.positioned:
        return stop("带位置核验缺少提议")
    if len(ev) == 1 and not ev[0].header:
        text = spans[0].text
        # A self-contained 原柜…作废…改接…柜 statement supplies both
        # endpoints. A notice citing another record still needs that record.
        direct = re.fullmatch(
            rf"采购项[ \t]*(?P<item>{item})[：:]原柜[ \t]*(?P<other>{CODE})[ \t]*作废[，,](?P<action>改接)[ \t]*(?P<target>{CODE})[ \t]*柜。?",
            text,
        )
        if direct and p.changes and norm(direct["other"]) != norm(direct["target"]):
            return Assessment(
                Mapping("bound", "同条指明原柜作废和改接柜位", spans, direct["target"]),
                "change",
                _marks(0, direct),
            )
        main = re.sub(r"[，,]后续依沿用与例外规则执行。?$", "", text)
        if REVISION.search(text) or _uncertain(main):
            return stop("单段存在变更、限制或未决条件，缺少独立核验")
        return Assessment(resolve(item, ev), "rules")
    active: dict[str, int] = {}
    provisional = False
    edges: dict[str, tuple[str, int]] = {}
    for i, e in enumerate(ev):
        t = e.span.text
        offsets: tuple[Mark, ...] = ()
        if e.header:
            fact = table(item, e, auxiliary=p.headers)
        elif REVISION.search(t):
            if not p.changes:
                return stop("未启用变更链核验")
            fact, offsets = _revision(item, t, i)
        else:
            fact = UNKNOWN if _uncertain(t) else interpret(item, e)
            if fact == UNKNOWN and p.scope:
                fact, offsets = _binding(item, t, i)
            if fact == UNKNOWN and p.changes:
                old = re.fullmatch(
                    r"(?:物资排程记录|备料清册摘录|备料清册|原清单)[：:]采购项[ \t]*"
                    + item
                    + r"[ \t]*(?:拟定从|按)"
                    + CAB
                    + r"(?:领料|办理出库)。?",
                    t,
                )
                if old:
                    fact = Fact("prior" if "拟定" in t else "assign", old["target"])
        provisional |= fact.kind == "prior"
        marks.extend(offsets)
        if not fact.target:
            return stop("存在未确认的表头、条件、撤销或指派，不按行序猜测")
        if fact.old:
            if fact.old in edges:
                return stop("同一旧柜存在多条替代通知")
            edges[fact.old] = (fact.target, i)
        else:
            if fact.target in active:
                return stop("重复指派需人工复核")
            active[fact.target] = i
    if edges:
        if len(active) != 1:
            return stop("变更缺少唯一原始记录")
        key, index = next(iter(active.items()))
        seen = {norm(key)}
        while key in edges:
            key, index = edges.pop(key)
            if norm(key) in seen:
                return stop("替代关系形成循环")
            seen.add(norm(key))
        if edges:
            return stop("撤销与原始柜号或后续变更不相连")
        return Assessment(
            Mapping("bound", "逐条核实旧柜撤销和替代柜位", (spans[index],), key),
            "change",
            tuple(marks),
        )
    if provisional:
        return stop("拟定方案尚未生效")
    if len(active) > 1:
        if p.conflicts and len({norm(k) for k in active}) == len(active):
            return Assessment(
                Mapping("ambiguous", "多条独立生效的指派互相冲突", spans),
                "conflict",
                tuple(marks),
            )
        return stop("未确认多条指派之间的关系")
    key, index = next(iter(active.items()))
    return Assessment(
        Mapping("bound", "核对表头、采购项和柜位列", (spans[index],), key),
        "table",
        tuple(marks),
    )
