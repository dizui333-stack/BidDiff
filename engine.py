"""Document parsing and evidence-based checks. No filenames participate in matching."""

import re
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from unicodedata import normalize
from zipfile import ZipFile

from docx import Document
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pypdf import PdfReader

FIELDS = ["设备名称", "型号", "数量", "单位"]
ALIASES = [
    ("采购项", "序号", "项号", "采购项编号", "项目编号"),
    ("名称", "设备名称", "产品名称", "货物名称", "品名"),
    ("型号", "规格", "规格型号", "设备型号"),
    ("数量", "采购数量", "投标数量"),
    ("单位", "计量单位"),
]
MAX = 12 * 1024 * 1024


def norm(x):
    return re.sub(r"\s+", "", normalize("NFKC", str(x))).casefold()


def value(v):
    return "" if v is None else str(v).strip()


def parse(filename, raw):
    if not 0 < len(raw) <= MAX:
        raise ValueError("文件为空或超过 12 MB")
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".docx", ".xlsx"):
        raise ValueError("请选择 PDF、DOCX 或 XLSX 文件")
    stream = BytesIO(raw)
    blocks = []
    tables = []
    merged = {}

    def block(loc, text):
        text = text.strip()
        if text:
            blocks.append({"loc": loc, "text": text})

    try:
        if ext != ".pdf":
            with ZipFile(stream) as z:
                if sum(x.file_size for x in z.infolist()) > 60 * 1024**2:
                    raise ValueError("文件解压后超过限制")
            stream.seek(0)
        if ext == ".pdf":
            pdf = PdfReader(stream)
            if pdf.is_encrypted or len(pdf.pages) > 160:
                raise ValueError("不支持加密或超过 160 页的 PDF")
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                if not text.strip():
                    raise ValueError(f"第 {i} 页缺少文字层，请提供可复制文本的 PDF")
                block(f"第 {i} 页", text)
        elif ext == ".docx":
            doc = Document(stream)
            for i, para in enumerate(doc.paragraphs, 1):
                block(f"段落 {i}", para.text)
            for i, table in enumerate(doc.tables, 1):
                tables.append(
                    (f"表 {i}", [[c.text for c in r.cells] for r in table.rows])
                )
        else:
            # Bound merge expansion before openpyxl materializes any merged cells.
            from xml.etree.ElementTree import iterparse
            from openpyxl.utils.cell import range_boundaries

            capacity = 1500000
            with ZipFile(stream) as archive:
                for path in archive.namelist():
                    if not path.startswith("xl/worksheets/") or not path.endswith(
                        ".xml"
                    ):
                        continue
                    with archive.open(path) as xml:
                        for _, element in iterparse(xml):
                            if element.tag.endswith("}mergeCell"):
                                x, y, u, v = range_boundaries(element.attrib["ref"])
                                capacity -= (u - x + 1) * (v - y + 1)
                                if u > 150 or v > 10000 or capacity < 0:
                                    raise ValueError("合并区域超过限制")
                            element.clear()
            stream.seek(0)
            book = load_workbook(
                stream, read_only=False, data_only=False, keep_links=False
            )
            try:
                for ws in book:
                    if (ws.max_row or 0) > 10000 or (ws.max_column or 0) > 150:
                        raise ValueError(f"{ws.title} 超过 10000 行或 150 列")
                    rows = [list(row) for row in ws.values]
                    for area in ws.merged_cells.ranges:
                        first = rows[area.min_row - 1][area.min_col - 1]
                        for y, x in area.cells:
                            rows[y - 1][x - 1] = first
                            merged[ws.title, y, x] = area.min_col
                    tables.append((ws.title, rows))
            finally:
                book.close()
    except Exception as e:
        if isinstance(e, ValueError) and str(e) and not str(e).isascii():
            raise
        raise ValueError("解析失败，请检查格式、加密状态或文件是否损坏") from e

    records = []
    for title, rows in tables:
        header_loc = None
        cols = None
        price_cols = None
        for i, r in enumerate(rows, 1):
            cells = [value(c) for c in r]
            if not any(cells):
                continue
            loc = f"{title} · 第 {i} 行"
            if ext == ".xlsx":
                loc = f"{title} · A{i}:{get_column_letter(len(r))}{i}"
            raw_row = " | ".join(cells)
            block(loc, raw_row)
            if not header_loc or any(norm(c) in ALIASES[0] for c in cells):
                header_loc = loc
            offset = len(raw_row.lstrip()) - len(raw_row)
            parts = []
            for j, cell in enumerate(cells, 1):
                start = max(0, min(len(blocks[-1]["text"]), offset))
                parts.append(
                    dict(
                        col=j,
                        text=cell,
                        start=start,
                        end=start + len(cell),
                        merged=(title, i, j) in merged,
                    )
                )
                offset += len(cell) + 3
            blocks[-1].update(cells=parts, header_loc=header_loc)
            # A horizontal merge cannot supply distinct fields in the equipment list.
            cells = [
                v if merged.get((title, i, j), j) == j else ""
                for j, v in enumerate(cells, 1)
            ]
            header = [norm(x) for x in cells]
            idx = [
                next((j for j, x in enumerate(header) if x in options), None)
                for options in ALIASES
            ]
            if idx[0] is not None and sum(j is not None for j in idx) >= 3:
                cols = idx
                price_headers = ("单价", "小计", "单价依据")
                price_cols = (
                    [header.index(k) for k in price_headers]
                    if all(header.count(k) == 1 for k in (*price_headers, "数量"))
                    and idx[3] == header.index("数量")
                    else None
                )
            elif cols:
                vals = [
                    cells[j] if j is not None and j < len(cells) else "" for j in cols
                ]
                if vals[0] and (any(vals[1:]) or len(vals[0]) < 18):
                    record = {"item": vals[0], "fields": vals[1:], "loc": loc}
                    if price_cols:
                        record["pricing"] = [
                            cells[j] if j < len(cells) else "" for j in price_cols
                        ]
                    records.append(record)
    if not blocks or sum(len(b["text"]) for b in blocks) > 1500000:
        raise ValueError("未读到内容或文本超过 150 万字符")
    return {"blocks": blocks, "records": records}


def suggestions(parsed):
    text = "\n".join(b["text"] for b in parsed["blocks"])
    matches = list(re.finditer(r"第\s*([0-9A-Za-z.-]+)\s*项", text))
    found = {}
    for i, m in enumerate(matches):
        part = text[
            m.start() : matches[i + 1].start()
            if i + 1 < len(matches)
            else m.end() + 600
        ]
        parts = re.split(
            r"(?:调整后为|现更正为|更正为|修改为|变更为)\s*[:：]?", part, 1
        )
        if len(parts) < 2:
            continue
        old = re.split(r"原要求为|新购[:：]|原为", parts[0])[-1].strip()
        new = re.split(r"[。\n；]", parts[1].strip(), 1)[0]
        new = re.sub(r"^新购[:：]\s*", "", new)
        fields = re.match(r"(.+?)[，, ]+\s*(.+?)[，,]\s*(\d+(?:\.\d+)?)\s*(\S+)$", new)
        if fields:
            found[m[1]] = {
                "item": m[1],
                "old": old[:240],
                "fields": list(fields.groups()),
            }
    dates = []
    for block in parsed["blocks"]:
        if re.search("截止|开标", block["text"]):
            dates += re.findall(
                r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?\s*\d{1,2}[:点时]\d{2}",
                block["text"],
            )
    return {"items": list(found.values()), "dates": dates}


def compare(expected, got):
    if not got or got.startswith("="):
        return "缺值"
    if not expected:
        return "待确认"
    return "相同" if norm(expected) == norm(got) else "不同"


def check(item, fields, parsed):
    rows = [r for r in parsed["records"] if norm(r["item"]) == norm(item)]
    if not rows:
        why = (
            "未找到该采购项"
            if parsed["records"]
            else "未识别采购项表头，请检查文件格式"
        )
        return {"status": "MISSING_EVIDENCE", "rows": [], "diff": [], "reason": why}
    if len(rows) > 1:
        return {
            "status": "UNCERTAIN",
            "rows": rows,
            "diff": [],
            "reason": "存在多条同号记录，需核实分项范围",
        }
    actual = rows[0]["fields"]
    diff = [compare(x, y) for x, y in zip(fields, actual)]
    if actual[2] and not actual[2].startswith("="):
        try:
            a, b = Decimal(fields[2]), Decimal(actual[2])
            if not a.is_finite() or not b.is_finite():
                raise InvalidOperation()
            diff[2] = "相同" if a == b else "不同"
        except InvalidOperation:
            diff[2] = "待确认"
    errors = [f for f, v in zip(FIELDS, diff) if v == "不同"]
    if errors:
        status, reason = "MISMATCH", "、".join(errors) + "与更正要求不一致"
    elif "待确认" in diff:
        status, reason = "UNCERTAIN", "字段含义不明确，需人工核实"
    elif "缺值" in diff:
        status, reason = "MISSING_EVIDENCE", "存在空值或未核实的公式"
    else:
        status, reason = "MATCHED", "四个字段均与更正要求一致"
    return {"status": status, "reason": reason, "rows": rows, "diff": diff}
