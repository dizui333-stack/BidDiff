"""Asymmetric verification on authorized original receipts."""

from dataclasses import dataclass, replace
from . import chains
from .graph import solve
import re
from .events import EventGraph, Mention, to_json
from .relations import Evidence, NONCURRENT, RISK
from . import subjects, columns, positions, actions
from .audit import norm

MODAL = re.compile(
    r"拟(?=[一-龥])|待.{0,8}批|待定|尚未|若(?=.)|如.{1,8}则|仅作.{0,8}参考|仅.{0,8}对比|旧台账|草案|预案|建议|仅登记|未核准|条件暂缓"
    r"|(?P<positive_only>计划(?=[一-龥])|须待|后方可|后方能|暂不|不采用|仅在|需另行|尚待|已停用|已撤销"
    r"|待复核|未批准|未生效|未获批|已登记|未通过|暂缓执行|不予执行|仅供参考)"
)
EDGE_MODAL = re.compile(
    r"拟(?=[一-鿿])|待.{0,8}批|待定|待复核|尚未|尚待|未(?:批准|生效|核准|获批|通过)|"
    r"若|如|仅在|须待|后方可|后方能|条件暂缓|仅作.{0,8}参考|仅供参考|仅.{0,8}对比|"
    r"旧台账|草案|预案|建议|计划(?=[一-鿿])|仅登记|暂不|暂缓执行|不采用|不予执行"
)
DENIED = re.compile(
    r"严禁|禁止|禁用|不得|切勿|驳回|拒绝|否决|退回|取消|废止|作废|失效|无效|停用|暂停|中止|终止|排除|不予|不同意|不批准|撤销"
    r"|(?:未|待|不|暂缓)(?:生效|批准|核准|有效|启用|确认|通过|执行)"
)
STATUS_MODAL = re.compile(MODAL.pattern.replace("|已登记", "") + "|" + DENIED.pattern)
AUTHORIZED = re.compile(r"(?:已|正式|准予|明确)*(?:生效|批准|核准|有效|启用|确认|通过|执行)+")
REGISTER_STATUS_WHITELIST = re.compile(
    r"^(?:仅登记(?:[（(]未核准[）)])?|已登记|初始登记|登记未核准|初始备料方案|已分配)$"
)
NON_STATUS_HEADER = re.compile(r"日期|批次|编号|时间|序号|经办|班组|分厂|工段|登记人|复核人|核准人")
STATUS_LIKE_HEADER = re.compile(r"状态|结论|标记|进度|批复|核准|审批")
BOUNDARY = "。；;，,！？!?:：\n"


def _registration_note(label: str, state: str) -> bool:
    if state in {"已登记", "已分配", "初始备料方案"}:
        return True
    return (
        norm(label) == "登记说明"
        and re.fullmatch(r"[一-龥]{1,12}(?:组提报|班常规配置)", state) is not None
        and not any(p.search(state) for p in (RISK, NONCURRENT, STATUS_MODAL))
    )


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    code: str
    reason: str
    graph: EventGraph | None


def _scan(i: int, e: Evidence) -> set[Mention]:
    text = e.span.text
    ids = {Mention(i, "item", m[1], m.span(1)) for m in positions.ENTITY.finditer(text)}
    if e.header:
        for label, s in zip(columns.SEP.split(e.header.text), columns.ranges(e.span)):
            role = columns.ROLES.get(norm(label))
            if role in {"item", "target"}:
                ids.add(
                    Mention(
                        i, "item" if role == "item" else "cabinet", text[slice(*s)], s
                    )
                )
    ids.update(Mention(i, "cabinet", k, s) for k, s in positions.tokens(text))
    if not e.header:
        for m in actions.ID.finditer(text):
            marked = text[: m.start()] + "@" + text[m.end() :]
            if not any(s.span == m.span() for s in ids) and re.search(
                actions.CAB, marked
            ):
                ids.add(Mention(i, "cabinet", m[0], m.span()))
    return ids


def check(item: str, receipts: tuple[Evidence, ...], proposal: EventGraph) -> Verdict:
    def fail(code: str, reason: str) -> Verdict:
        return Verdict(False, code, reason, None)

    try:
        to_json(proposal)
    except (ValueError, TypeError, RecursionError, AttributeError):
        return fail("span", "invalid schema")
    if any(n.source == "human" for n in proposal.nodes):
        return fail("scope", "external human decision")
    if not item or not receipts or any(e.span.role != "tech" for e in receipts):
        return fail("scope", "technical receipts required")

    def valid(row: int, span: tuple[int, int], value: str | None = None) -> bool:
        if not 0 <= row < len(receipts):
            return False
        t = receipts[row].span.text
        return 0 <= span[0] < span[1] <= len(t) and (
            value is None or t[slice(*span)] == value
        )

    def sentence_scope(row: int, span: tuple[int, int]) -> bool:
        text = receipts[row].span.text
        return (
            0 <= span[0] <= len(text)
            and 0 < span[1] <= len(text)
            and span[0] < span[1]
            and (span[0] == 0 or text[span[0] - 1] in BOUNDARY)
            and (span[1] == len(text) or text[span[1]] in BOUNDARY)
        )

    if any(not valid(m.row, m.span, m.text) for m in proposal.mentions):
        return fail("span", "mention mismatch")
    used: set[Mention] = set()
    declared = set(proposal.mentions)
    for n in proposal.nodes:
        if (
            not valid(n.row, n.item_span, n.item)
            or not valid(n.row, n.cabinet_span, n.cabinet)
            or not valid(n.row, n.scope_span)
            or (n.action_span is not None and not valid(n.row, n.action_span))
            or any(not valid(n.row, s) for _, s in n.cells)
            or n.item_span == n.cabinet_span
        ):
            return fail("span", "node mismatch")
        used.add(Mention(n.row, "item", n.item, n.item_span))
        used.add(Mention(n.row, "cabinet", n.cabinet, n.cabinet_span))
    for edge in proposal.edges:
        if (
            not valid(edge.row, edge.old_span, edge.old)
            or not valid(edge.row, edge.scope_span)
            or not valid(edge.row, edge.revoke_span)
            or (edge.effect_span is not None and not valid(edge.row, edge.effect_span))
            or bool(edge.new) != (edge.new_span is not None)
            or (edge.kind == "supersede") != bool(edge.new)
            or (edge.new_span and not valid(edge.row, edge.new_span, edge.new))
        ):
            return fail("span", "edge mismatch")
        used.add(Mention(edge.row, "cabinet", edge.old, edge.old_span))
        if edge.new_span:
            used.add(Mention(edge.row, "cabinet", edge.new, edge.new_span))
        # Only the frozen parser can certify a second occurrence in a
        # reference or a target cell for the very same operation.
        step = chains.parse(item, receipts[edge.row])
        if (
            step.old
            and step.old == edge.old
            and step.target == edge.new
            and step.marks.get("old") == edge.old_span
            and step.marks.get("target") == edge.new_span
            and step.marks.get("revoke") == edge.revoke_span
            and step.reference == edge.reference
        ):
            for mark, value in (("cited", edge.old), ("cell", edge.new)):
                if mark in step.marks:
                    used.add(Mention(edge.row, "cabinet", value, step.marks[mark]))
        elif receipts[edge.row].header:
            row_mentions = _scan(edge.row, receipts[edge.row])
            if any(
                m.role == "cabinet"
                and norm(m.text) not in {norm(edge.old), norm(edge.new)}
                for m in row_mentions
            ) or any(m not in declared for m in row_mentions):
                return fail("table", "unverified embedded change")
            used.update(
                m
                for m in row_mentions
                if m.role == "cabinet"
                and norm(m.text) in {norm(edge.old), norm(edge.new)}
            )
    scanned = {m for i, e in enumerate(receipts) for m in _scan(i, e)}
    if not (scanned | used) <= declared:
        return fail("coverage", "omitted mention")
    if {m.row for m in used} != set(range(len(receipts))):
        return fail("coverage", "unexplained row")
    for m in declared:
        if m.role == "cabinet" and m not in used:
            return fail("coverage", "unexplained cabinet")
    if item != proposal.item or len({n.id for n in proposal.nodes}) != len(
        proposal.nodes
    ):
        return fail("scope", "identity mismatch")
    attrs = subjects.inspect(item, receipts)

    def inside(scope: tuple[int, int], s: tuple[int, int] | None) -> bool:
        return s is None or scope[0] <= s[0] < s[1] <= scope[1]

    for n in proposal.nodes:
        scope_spans = (n.item_span, n.cabinet_span, n.action_span)
        item_shared = (
            n.source == "text"
            and not inside(n.scope_span, n.item_span)
            and any(
                x.row == n.row and x.id != n.id
                for x in proposal.nodes
            )
        )
        if (
            n.item != item
            or not all(
                inside(n.scope_span, s) or (s == n.item_span and item_shared)
                for s in scope_spans
            )
            or Mention(n.row, "item", item, n.item_span) not in scanned
            or (n.source == "text" or n.kind != "assign")
            and n.kind in ("assign", "approve_register", "excluded")
            and not n.action_span
        ):
            return fail("scope", "node outside subject scope")
        if n.source == "text" and not sentence_scope(n.row, n.scope_span):
            return fail("scope", "text scope is not a sentence boundary")
        if n.source == "text":
            trailing = receipts[n.row].span.text[n.scope_span[1] :]
            siblings = [x for x in proposal.nodes if x.row == n.row and x.id != n.id]
            if trailing and MODAL.search(trailing) and not siblings:
                return fail("pending", "unresolved trailing condition")
        if n.kind == "cite" and not attrs.rows[n.row].aside:
            return fail("scope", "unsupported citation")
    for edge in proposal.edges:
        if (
            edge.item != item
            or not any(
                m.row == edge.row
                and m.role == "item"
                and m.text == item
                and inside(edge.scope_span, m.span)
                for m in scanned
            )
            or not all(
                inside(edge.scope_span, s)
                for s in (
                    edge.old_span,
                    edge.new_span,
                    edge.revoke_span,
                    edge.effect_span,
                )
            )
            or any(
                n.row == edge.row and n.cabinet_span == edge.old_span
                for n in proposal.nodes
            )
        ):
            return fail("scope", "invalid edge scope")
        if not sentence_scope(edge.row, edge.scope_span):
            return fail("scope", "edge scope is not a sentence boundary")
    for i, attr in enumerate(attrs.rows):
        if attr.role == "conditional" and any(
            n.kind == "assign" and n.row == i for n in proposal.nodes
        ):
            return fail("scope", "conditional subject")
        if (
            attr.role == "reference"
            or (attr.role == "unknown" and len(attr.mentions) != 1)
            or any(
                m.role == "item"
                and m.row == i
                and m.text != item
                and not any(
                    (a.start, a.end) == m.span and a.role in ("reference", "excluded")
                    for a in attr.mentions
                )
                for m in scanned
            )
        ):
            return fail("scope", "unverified other subject")

    def modal(i: int, scope: tuple[int, int], _s: tuple[int, int]) -> bool:
        return bool(EDGE_MODAL.search(receipts[i].span.text[slice(*scope)]))

    legacy = set()
    for edge in proposal.edges:
        if modal(edge.row, edge.scope_span, edge.revoke_span):
            return fail("revoke_modal", "conditional change")
    for n in proposal.nodes:
        if (
            n.kind == "excluded"
            and n.action_span
            and modal(n.row, n.scope_span, n.action_span)
            and not any(
                x.row == n.row and x.kind == "assign" and x.id != n.id
                for x in proposal.nodes
            )
        ):
            return fail("revoke_modal", "conditional exclusion")
        ev = receipts[n.row]
        # A proposal can deliberately truncate scope before a trailing condition.
        # Check the authorized subject row, not a proposer-selected substring.
        if n.kind in ("assign", "approve_register") and n.source == "text":
            scope = ev.span.text[slice(*n.scope_span)]
            if MODAL.search(scope) or DENIED.search(scope):
                return fail("pending", "unresolved assignment condition")
            for denial in DENIED.finditer(ev.span.text):
                if not any(
                    x.row == n.row and x.kind in ("excluded", "pending")
                    and inside(x.scope_span, denial.span())
                    and not inside(x.scope_span, n.cabinet_span)
                    for x in proposal.nodes
                ):
                    return fail("pending", "unresolved denial outside scope")
        if (n.source == "table") != bool(ev.header or columns.SEP.search(ev.span.text)):
            return fail("table", "source mismatch")
        if n.source == "table":
            if not ev.header:
                return fail("table", "missing header")
            value_ranges = columns.ranges(ev.span)
            header_ranges = columns.ranges(ev.header)
            values = [ev.span.text[slice(*s)] for s in value_ranges]
            if n.kind in ("assign", "approve_register") and any(
                DENIED.search(value) for value in values
            ):
                return fail("table", "denied assignment")
            if (
                not value_ranges
                or not header_ranges
                or len(value_ranges) != len(header_ranges)
                or len(n.cells) != len(value_ranges)
                or any(
                    span != value_ranges[i]
                    for i, (_, span) in enumerate(n.cells)
                )
            ):
                return fail("table", "physical cell boundaries do not match")
            item_cells = [i for i, value in enumerate(values) if value == item]
            target_cells = [i for i, value in enumerate(values) if value == n.cabinet]
            if len(item_cells) != 1 or len(target_cells) != 1:
                return fail("table", "item and target columns are not unique")
            for i, value in enumerate(values):
                if i not in (item_cells[0], target_cells[0]) and positions.tokens(value):
                    return fail("table", "unexplained cabinet mention")
            cells = tuple(n.cells)
            status_indices = [
                i for i, (_, span) in enumerate(cells) if span == n.action_span
            ]
            if len(status_indices) > 1:
                return fail("table", "duplicate status cells")
            status_index = status_indices[0] if status_indices else None
            header_labels = [ev.header.text[slice(*s)] for s in header_ranges]
            header_roles = [columns.ROLES.get(norm(lbl), "") for lbl in header_labels]
            real_status_cols = [
                i
                for i, (role, lbl) in enumerate(zip(header_roles, header_labels))
                if role == "status" or (not role and STATUS_LIKE_HEADER.search(lbl))
            ]
            if len(real_status_cols) > 1:
                return fail("table", "duplicate status columns")
            if (
                values[item_cells[0]] != ev.span.text[slice(*n.item_span)]
                or values[target_cells[0]] != ev.span.text[slice(*n.cabinet_span)]
                or header_roles[item_cells[0]] in ("target", "status", "note", "reviewer", "team", "area")
                or header_roles[target_cells[0]] in ("item", "status", "note", "reviewer", "team", "area", "index")
            ):
                return fail("table", "invalid cell roles")
            if status_index is None:
                if real_status_cols:
                    return fail("table", "omitted status column")
                if n.kind not in ("register", "assign") or n.action_span is not None:
                    return fail("table", "invalid statusless claim")
                legacy.add(n.row)
                continue
            if real_status_cols and status_index != real_status_cols[0]:
                return fail("table", "status column mismatch")
            status_hdr_role = header_roles[status_index]
            status_hdr_lbl = header_labels[status_index]
            if status_hdr_role in ("item", "target", "index", "team", "reviewer", "area", "medium", "shield", "temperature") or (
                not real_status_cols and NON_STATUS_HEADER.search(status_hdr_lbl)
            ):
                return fail("table", "non-status header cannot authorize status")
            state = values[status_index]
            if n.kind == "register":
                if status_hdr_role == "note":
                    if not _registration_note(status_hdr_lbl, state):
                        return fail("table", "invalid registration note")
                elif not REGISTER_STATUS_WHITELIST.fullmatch(state.strip()):
                    return fail("table", "invalid status value")
            elif (
                STATUS_MODAL.search(state)
                or (norm(state) not in columns.ACTIVE and (
                    not real_status_cols or not AUTHORIZED.fullmatch(state)
                ))
            ):
                return fail("table", "invalid status value")
            if n.kind not in ("assign", "approve_register", "register"):
                return fail("table", "status does not authorize this node")
    if legacy:
        old = {norm(e.old) for e in proposal.edges}
        proposal = replace(
            proposal,
            nodes=tuple(
                replace(n, kind="register")
                if n.row in legacy and norm(n.cabinet) in old
                else n
                for n in proposal.nodes
            ),
        )
        result = solve(proposal)
        for row in legacy:
            if result.code == "conflict" and row in result.evidence_rows:
                continue
            if (
                len(result.path) > 1
                and result.path[0] == row
                and row not in result.evidence_rows
            ):
                continue
            return fail("table", "statusless table cannot authorize a decision")
    registered = {norm(n.cabinet) for n in proposal.nodes if n.kind == "register"}
    if any(
        n.kind == "approve_register" and norm(n.cabinet) not in registered
        for n in proposal.nodes
    ):
        return fail("coverage", "approval lacks matching registration")
    return Verdict(True, "ok", "verified", proposal)
