import pytest

from backend.kernel.audit import Catalog, Span
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.columns import read_columns


def records(header: str, row: str, item: str = "807"):
    catalog = Catalog(
        (
            Span(1, "tech", "tech · T1", header, 0),
            Span(1, "tech", "tech · T2", row, 1),
        )
    )
    return read_columns(catalog, item)


def joint(item: str, header: str, row: str):
    return assess(item, records(header, row, item), Plan(Policy(joint=True)))


@pytest.mark.parametrize(
    "header,row,key",
    [
        (
            "物料采购项 | 配属柜位 | 生效结论 | 核准人",
            "807 | K-9 | 核准有效 | 陈工",
            "K-9",
        ),
        (
            "序号 | 采购编号 | 归属班组 | 生效判别 | 配属机柜 | 备考",
            "01 | 807 | 浮选甲班 | 批准生效 | ORE-31 | 一系列槽",
            "ORE-31",
        ),
        ("分厂 | 物料项 | 指派柜位 | 审批状态", "东区 | 807 | AC-56 | 生效", "AC-56"),
        (
            "采购项 | 对应柜位 | 登记结论 | 经办人",
            "807 | AC-35 | 仅登记（未核准） | 孙工",
            "",
        ),
    ],
)
def test_alias_headers_and_approval_state_are_checked(header, row, key):
    result = joint("807", header, row)
    assert result.mapping.key == key
    if key:
        assert result.code == "joint"
        assert [c.value for c in result.columns if c.role == "target"] == [key]


@pytest.mark.parametrize(
    "header,row",
    [
        (
            "采购项 | 执行柜位 | 核定柜位 | 生效状态 | 备注",
            "807 | DRY-31 | DRY-32 | 生效 | 一号窑变频改造",
        ),
        ("采购项 | 对应柜位 | 状态 | 状态", "807 | K-9 | 生效 | 生效"),
        ("采购项 | 对应柜位 | 审批状态 | 终审意见", "807 | K-9 | 生效 | 已生效"),
        ("采购项 | 对应柜位 | 审批状态", "807 | K-9 | 条件暂缓（待复会定夺）"),
    ],
)
def test_unknown_or_competing_roles_stop(header, row):
    assert joint("807", header, row).mapping.state == "review"
