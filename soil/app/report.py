"""One HTML file from the modules' summary.json. It quotes them; it adds no reading of its own."""

from __future__ import annotations

import base64
import io
import json
from html import escape
from pathlib import Path

from .intake import RESULTS, ROLE_NAMES

NAME = "报告.html"
SETTING_NAMES = {
    "group": "分组列",
    "block": "区组列",
    "variables": "环境因子",
    "latitude": "纬度列",
    "longitude": "经度列",
}
STYLE = """
:root{--ink:#1d2b26;--soft:#5b6b64;--line:#d9e0dc;--ground:#f5f7f5;--card:#fff;--mark:#0b6b4f;--warn:#8a4b00;--warnbg:#fff5e6}
*{box-sizing:border-box}body{margin:0;background:var(--ground);color:var(--ink);
font:16px/1.75 "PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 20px 80px}h1{font-size:28px;margin:0 0 4px}
h2{font-size:21px;margin:44px 0 12px;padding-bottom:6px;border-bottom:2px solid var(--mark)}
h3{font-size:18px;margin:0 0 4px}p{margin:8px 0}.soft{color:var(--soft);font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin:16px 0;overflow-wrap:anywhere}
.key{display:grid;grid-template-columns:200px 1fr;gap:18px;align-items:start}.key img{width:100%;border:1px solid var(--line)}
.key.alone{grid-template-columns:1fr}.lead{font-weight:600}.limit{border-left:3px solid #d9a441;padding-left:12px;font-size:15px}
.warn{background:var(--warnbg);border-color:#ecc98f;color:var(--warn)}figure{margin:16px 0}figure img{max-width:100%}
figcaption{font-size:14px;color:var(--soft)}ul{padding-left:22px;margin:8px 0}a{color:var(--mark)}summary{cursor:pointer;color:var(--mark)}
code{font-size:13px}@media(max-width:640px){.key{grid-template-columns:1fr}}
@media print{body{background:#fff}.card{break-inside:avoid}details>*{display:block}}
"""


def e(text) -> str:
    return escape(str(text), quote=True)


def picture(path: Path, width: int | None = None) -> str:
    """The PNG as a data URI, made smaller when only a thumbnail is needed."""
    raw = path.read_bytes()
    if width:
        from PIL import Image

        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.thumbnail((width, width * 2))
        small = io.BytesIO()
        image.save(small, "PNG", optimize=True)
        raw = small.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def bullets(items, kind: str = "") -> str:
    return f"<ul{f' class={kind}' if kind else ''}>" + "".join(f"<li>{e(i)}</li>" for i in items) + "</ul>"


def shown(record: dict) -> list[dict]:
    return [f for f in record["figures"] if f["file"].lower().endswith(".png")]


def key_card(name: str, record: dict, base: Path) -> str:
    figures = shown(record)
    image = ""
    if figures:
        image = (
            f'<a href="#{e(name)}"><img alt="{e(figures[0]["title"]["zh"])}" '
            f'src="{picture(base / figures[0]["file"], 640)}"></a>'
        )
    limit = f'<p class="limit">局限：{e(record["limits"][0]["zh"])}</p>' if record["limits"] else ""
    return (
        f'<div class="card key{"" if image else " alone"}">{image}<div>'
        f'<p class="lead">{e(record["findings"][0]["text"]["zh"])}</p>{limit}'
        f'<p class="soft"><a href="#{e(name)}">看这项分析的全部结果</a></p></div></div>'
    )


def section(name: str, entry: dict, record: dict, base: Path) -> str:
    parts = [f'<section class="card" id="{e(name)}"><h3>{e(entry["title"])}</h3>']
    parts.append(f'<p class="soft">{e(record["question"]["zh"])}</p>')
    parts.append(bullets(f["text"]["zh"] for f in record["findings"]))
    for item in shown(record):
        parts.append(
            f'<figure><img alt="{e(item["title"]["zh"])}" src="{picture(base / item["file"])}">'
            f"<figcaption>{e(item['title']['zh'])}（<code>{e(item['file'])}</code>）</figcaption></figure>"
        )
    if record["limits"]:
        parts.append('<div class="limit"><b>这项分析不能说明什么</b>')
        parts.append(bullets(i["zh"] for i in record["limits"]) + "</div>")
    if record["tables"]:
        links = "".join(
            f'<li><a href="modules/{e(name)}/{e(t["file"])}">{e(t["file"])}</a>：{e(t["title"]["zh"])}</li>'
            for t in record["tables"]
        )
        parts.append(f"<details><summary>结果表（可以用 Excel 打开）</summary><ul>{links}</ul></details>")
    parts.append("</section>")
    return "".join(parts)


def value_text(value) -> str:
    if isinstance(value, list):
        return "、".join(map(str, value)) or "无"
    return "无" if value in (None, "") else str(value)


def methods(done: list[tuple[str, dict, dict]], software: str) -> str:
    parts = []
    for language, heading in (("zh", "中文"), ("en", "English")):
        text = (" " if language == "en" else "").join(r["method"][language].strip() for _, _, r in done)
        parts.append(f'<div class="card"><h3>{heading}</h3><p>{e(text)}</p></div>')
    tools = {}
    for _, entry, _ in done:
        for tool in entry["tools"]:
            tools[(tool["name"], str(tool["version"]))] = tool
    rows = [f"{t['name']} {t['version']}（{t['licence']}）：{t['citation']}" for t in tools.values()]
    parts.append(
        f'<div class="card"><h3>软件版本</h3><p>{e(software)}</p>{bullets(rows) if rows else ""}</div>'
    )
    items = []
    for _, entry, record in done:
        settings = "；".join(
            f"{SETTING_NAMES.get(k, k)}={value_text(v)}" for k, v in record["settings"].items()
        )
        items.append(f"{entry['title']}：{settings or '无'}")
    parts.append(f'<details class="card"><summary>各项分析用的参数</summary>{bullets(items)}</details>')
    return "".join(parts)


def build(folder: Path, state: dict, changed: bool = False) -> Path:
    results = folder / RESULTS
    done, unsuited, other = [], [], []
    for name, entry in state["modules"].items():
        record_path = results / "modules" / name / "summary.json"
        if entry["status"] != "done":
            other.append((name, entry))
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        (done if record["state"] == "completed" else unsuited).append((name, entry, record))
    page = ["<h1>土壤群落分析报告</h1>"]
    count = f"，{state['samples']} 个样品" if state.get("samples") else ""
    page.append(f'<p class="soft">{e(state["finished"])} 生成{count}</p>')
    if changed:
        page.append(
            '<div class="card warn"><b>表格在分析之后改过。</b>下面还是改之前的结果，请重新运行 run。</div>'
        )
    failed = [entry["title"] for _, entry in other if entry["status"] == "failed"]
    if failed:
        page.append(
            f'<div class="card warn"><b>有 {len(failed)} 项分析出错，没有结果：</b>{e("、".join(failed))}。'
            '原因见<a href="#undone">没有做成的分析</a>。</div>'
        )
    if state["guesses"]:
        page.append(
            '<div class="card warn"><b>先核对这几条。</b>这是程序看表猜的，猜错了下面的结果就不对：'
            f"{bullets(state['guesses'])}要改就在 soil.yaml 里写明，再运行一次。</div>"
        )
    page.append("<h2>主要发现</h2>")
    leading = [item for item in done if item[2]["findings"]]
    if leading:
        page.append('<p class="soft">每项分析的第一条结论。</p>')
    else:
        page.append("<p>没有得到结论，原因见下面。</p>")
    page += [key_card(name, record, results / "modules" / name) for name, _, record in leading]
    if done:
        page.append("<h2>每项分析的全部结果</h2>")
        page += [section(name, entry, record, results / "modules" / name) for name, entry, record in done]
    if unsuited or other:
        page.append('<h2 id="undone">没有做成的分析</h2>')
        for name, entry, record in unsuited:
            page.append(
                f'<div class="card" id="{e(name)}"><h3>{e(entry["title"])}：这组数据不适用</h3>'
                f'<p class="soft">{e(record["question"]["zh"])}</p>{bullets(i["zh"] for i in record["limits"])}</div>'
            )
        words = {"failed": "出错了", "blocked": "缺东西，没有做", "skipped": "按要求跳过"}
        for name, entry in other:
            note = f'<p class="soft">完整记录在 {RESULTS}/logs/{e(name)}.txt</p>' if "key" in entry else ""
            page.append(
                f'<div class="card" id="{e(name)}"><h3>{e(entry["title"])}：{words[entry["status"]]}</h3>'
                f'<p class="soft">{e(entry["question"])}</p><p>{e(entry["error"])}</p>{note}</div>'
            )
    if done:
        page.append("<h2>方法（改一改可以放进论文）</h2>")
        page.append(methods(done, state.get("software", "")))
    page.append("<h2>表格是怎么读的</h2><div class='card'>")
    page.append(bullets(f"{ROLE_NAMES.get(role, role)}：{name}" for role, name in state["found"].items()))
    page.append(bullets(state["changes"]) if state["changes"] else "<p>没有做任何转换。</p>")
    if state["notes"]:
        page.append(f"<p><b>注意</b></p>{bullets(state['notes'])}")
    page.append("<p class='soft'>原来的文件没有改动；整理过的表在 soil_results/tables/。</p></div>")
    html = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>土壤群落分析报告</title><style>{STYLE}</style></head><body><main>"
        + "\n".join(page)
        + "</main></body></html>\n"
    )
    target = results / NAME
    target.write_text(html, encoding="utf-8")
    return target
