"""soil.py: messy tables are read right or refused, modules are found by their folder, one failure stays one."""

import json
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import soil  # noqa: E402
from app import intake, report, runner  # noqa: E402

ABUNDANCE = "id,S-1,S-2,S-3,S-4\nf1,1,2,3,4\nf2,5,6,7,8\n"
GROUPS = "sample,treat,plot,pH\nS-1,对照,A,6.1\nS-2,对照,B,6.2\nS-3,施肥,A,6.3\nS-4,施肥,B,6.4\n"

FAKE = """
import sys
from pathlib import Path
sys.path.insert(0, {root!r})
import community as c
inputs, settings, out = c.start(__file__)
Path({log!r}).open("a").write(Path(__file__).parent.name + "\\n")
{body}
"""
WRITE = """
t = lambda text: {"zh": text, "en": "EN"}
table = c.read_abundance(inputs["abundance"])
c.write_table(out / "t.tsv", table, index=True)
c.write_summary(out / "summary.json", module=Path(__file__).parent.name, question=t("问什么"), method=t("怎么算。"),
    findings=[{"text": t(f"总和 {table.to_numpy().sum():.0f} <b>"), "values": {}}], limits=[t("说明不了因果")],
    tables=[{"file": "t.tsv", "title": t("表")}], settings=settings)
"""
UNSUITED = """
t = lambda text: {"zh": text, "en": "EN"}
c.write_summary(out / "summary.json", module=Path(__file__).parent.name, question=t("问什么"), method=t("怎么算。"),
    findings=[], limits=[t("每组至少要 5 个样品")], state="not_applicable")
"""


@pytest.fixture
def modules(tmp_path):
    """A folder of made-up modules and the log of which of them ran."""
    root, log = tmp_path / "modules", tmp_path / "ran.txt"
    log.touch()

    def add(name, body=WRITE, inputs="abundance: {required: true, zh: 丰度, en: a}", settings="{}"):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run.py").write_text(FAKE.format(root=str(ROOT), log=str(log), body=body))
        (folder / "module.yaml").write_text(
            f"name: {name}\ntitle: {{zh: 模块{name}, en: x}}\nquestion: {{zh: 问, en: q}}\ninputs:\n  {inputs}\n"
            f"settings: {settings}\noutputs: [summary.json]\ntools: []\nexample: {{inputs: {{}}}}\n"
        )
        return folder

    add.root, add.log = root, log
    return add


def put(folder, **files):
    folder.mkdir(exist_ok=True)
    for name, text in files.items():
        target = folder / name.replace("__", ".")
        target.write_bytes(text) if isinstance(text, bytes) else target.write_text(text, encoding="utf-8")
    return folder


def read(folder, declared=("abundance", "groups", "taxonomy", "ko")):
    return intake.prepare(folder, set(declared))


def clean(found, role="abundance"):
    assert not found.problems, found.problems
    frame = found.tables[role]
    return frame.set_index(frame.columns[0])


EXPECTED = pd.DataFrame({"S-1": [1, 5], "S-2": [2, 6], "S-3": [3, 7], "S-4": [4, 8]}, index=["f1", "f2"])


@pytest.mark.parametrize(
    "text, said",
    [
        (ABUNDANCE, "逗号"),
        (ABUNDANCE.encode("utf-8-sig"), "BOM"),
        (ABUNDANCE.replace("id", "特征").encode("gbk"), "GBK"),
        (ABUNDANCE.replace(",", "\t").encode("utf-16"), "UTF-16"),
        (ABUNDANCE.replace(",", ";"), "分号"),
        ("id,f1,f2\nS-1,1,5\nS-2,2,6\nS-3,3,7\nS-4,4,8\n", "已转成每列一个样品"),
        ("\n" + ABUNDANCE.replace("\n", "\n\n"), "空行"),
        (ABUNDANCE.replace("\n", ",,\n"), "删去 2 个空列|逗号"),
        (ABUNDANCE.replace("f1,1", " f1 , 1 "), "多余的空格"),
        ("表1 各样品丰度,,,,\n" + ABUNDANCE + "注：单位为条数,,,,\n", "标题或说明"),
        (ABUNDANCE.replace("id,", ""), "右移一格"),
        (ABUNDANCE.replace("S-", "s_"), "S-1"),
        (ABUNDANCE.replace("S-1", "Ｓ-1"), "Ｓ-1→S-1"),
        (ABUNDANCE + "合计,6,8,10,12\n", "合计"),
        ("id,S-1,S-2,S-3,S-4,total\nf1,1,2,3,4,10\nf2,5,6,7,8,26\n", "正好是其他列之和"),
    ],
)
def test_the_usual_damage_is_undone_and_told(tmp_path, text, said):
    folder = put(tmp_path / "d", abundance__csv=text, groups__csv=GROUPS)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    found = read(folder)
    assert (clean(found).astype(float) == EXPECTED).all().all()
    assert re.search(said, "\n".join(found.changes)), found.changes
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


@pytest.mark.parametrize(
    "abundance, groups, said",
    [
        (ABUNDANCE.replace("S-4", "S-04"), GROUPS, "S-04 是不是 S-4"),
        (ABUNDANCE.replace("5,6", ",6"), GROUPS, "f2 在样品 S-1 里是空的"),
        (ABUNDANCE.replace("5,6", "ND,6"), GROUPS, "是“ND”"),
        (ABUNDANCE.replace("5,6", "-5,6"), GROUPS, "大于等于 0"),
        (ABUNDANCE.replace("f2", "f1"), GROUPS, "不止一行"),
        (ABUNDANCE.replace("S-2", "S-1"), GROUPS, "列名重复：S-1"),
        (ABUNDANCE.replace("f2", "1-Sep"), GROUPS, "改成了日期"),
        (ABUNDANCE.replace("S-", "Q"), GROUPS, "没有一个样品名和分组表对得上"),
        (ABUNDANCE.replace("f2,5,6,7,8", "f2,0,0,0,0").replace("1,2", "0,2"), GROUPS, "S-1 的丰度全是 0"),
        (ABUNDANCE, GROUPS.replace("S-2,对照", "S-2,"), "样品 S-2 是空的"),
        (ABUNDANCE, GROUPS.replace("S-2,对照", "S-1,对照"), "S-1 出现了不止一行"),
        (ABUNDANCE, GROUPS.replace("对照,B", "Ctrl,B").replace("对照", "ctrl"), "只差大小写"),
        (ABUNDANCE, GROUPS.replace("6.2", "<0.1"), "低于检出限"),
    ],
)
def test_what_could_mean_two_things_stops_with_its_place(tmp_path, abundance, groups, said):
    found = read(put(tmp_path / "d", abundance__csv=abundance, groups__csv=groups))
    assert re.search(re.escape(said), "\n".join(found.problems)), found.problems


def test_columns_are_guessed_and_the_configuration_wins(tmp_path):
    folder = put(tmp_path / "d", 丰度__csv=ABUNDANCE, 分组__csv=GROUPS.replace("6.4", "未测"))
    found = read(folder)
    assert found.roles == {"group": "treat", "block": "plot", "variables": ["pH"]}
    assert list(clean(found, "groups")["pH"]) == ["6.1", "6.2", "6.3", "NA"] and len(found.guesses) == 3
    put(folder, soil__yaml="分组列：plot\nblock: 无\n环境因子列: []\n")
    found = read(folder)
    assert found.roles == {"group": "plot", "block": None, "variables": []} and not found.guesses
    put(folder, soil__yaml="group: 土地\n")
    assert "不在分组表里" in read(folder).problems[0]
    put(folder, soil__yaml="gruop: treat\n")
    assert "不认识“gruop”" in read(folder).problems[0]


def test_a_workbook_with_all_tables_and_separate_soil_properties(tmp_path):
    book = openpyxl.Workbook()
    rows = {
        "丰度": [["OTU", "S1", "S2"], ["f1", 1, 2.0], ["f2", 3, 0]],
        "分组": [["样品编号", "处理"], ["S1", "甲"], ["S2", "乙"]],
        "环境因子": [["因子", "S2", "S1"], ["有机碳", 3.5, 2.5]],
        "分类": [["OTU", "Taxon"], ["f1", "d__Bacteria; p__Actinomycetota; g__"], ["f2", "Unassigned"]],
    }
    for name, lines in rows.items():
        sheet = book.create_sheet(name)
        for line in lines:
            sheet.append(line)
    (tmp_path / "d").mkdir()
    book.save(tmp_path / "d" / "数据.xlsx")
    found = read(tmp_path / "d")
    assert clean(found).loc["f1"].to_dict() == {"S1": "1", "S2": "2"}
    assert clean(found, "groups")["有机碳"].to_dict() == {"S1": "2.5", "S2": "3.5"}
    assert clean(found, "taxonomy")["phylum"].to_dict() == {"f1": "Actinomycetota", "f2": "NA"}


def test_taxonomy_inside_the_abundance_table_and_missing_rows(tmp_path):
    text = "# Constructed from biom file\n#OTU ID\tS-1\tS-2\tS-3\tS-4\ttaxonomy\nf1\t1\t2\t3\t4\tk__Bacteria; p__X\n"
    text += "f2\t5\t6\t7\t8\tk__Archaea; p__\n"
    folder = put(tmp_path / "d", table_otu__txt=text, groups__csv=GROUPS)
    found = read(folder)
    assert (clean(found).astype(float) == EXPECTED).all().all()
    assert clean(found, "taxonomy")["domain"].to_dict() == {"f1": "Bacteria", "f2": "Archaea"}
    put(folder, taxonomy__csv="id,phylum\nf1,X\n")
    assert "1 个特征在这里找不到，例如 f2" in read(folder).problems[0]


def test_ko_numbers_serve_both_inputs_and_dropped_samples_leave(tmp_path):
    folder = put(tmp_path / "d", counts__csv=ABUNDANCE.replace("f", "K0000"), groups__csv=GROUPS)
    put(folder, soil__yaml="drop_samples: [S-4]\n")
    found = read(folder)
    assert list(clean(found, "ko").columns) == ["S-1", "S-2", "S-3"] and len(found.tables["groups"]) == 3


def test_two_files_for_one_role_are_not_chosen_between(tmp_path):
    folder = put(tmp_path / "d", otu1__csv=ABUNDANCE, otu2__csv=ABUNDANCE, groups__csv=GROUPS)
    assert "有 2 张表都像“丰度表”" in read(folder).problems[0]
    put(folder, soil__yaml="files: {abundance: otu2.csv}\n")
    assert read(folder).found["abundance"] == "otu2.csv"


def test_names_match_only_when_there_is_one_way():
    match = intake.match_names
    assert match(["X1.A", "b 2"], ["1-A", "B2"]) == ({"X1.A": "1-A", "b 2": "B2"}, [])
    assert match(["S1-1"], ["S11"])[1] == ["S1-1"] and match(["S1"], ["S01"])[1] == ["S1"]
    assert match(["a-1", "a.1"], ["a_1"])[1] == ["a-1", "a.1"]


def test_run_keeps_going_reuses_and_forgets(tmp_path, modules, capsys):
    modules("good", settings="{block: {default: '', zh: 区组, en: b}}")
    modules("bad", body="raise SystemExit('bad: 第 3 行 <坏了>')")
    modules("silent", body="")
    modules("few", body=UNSUITED)
    modules("tree", inputs="tree: {required: true, zh: 系统发育树, en: t}")
    broken = modules("broken")
    (broken / "module.yaml").write_text("name: broken\n")
    folder = put(tmp_path / "d", abundance__csv=ABUNDANCE, groups__csv=GROUPS)
    arguments = ["run", str(folder), "--modules", str(modules.root)]
    assert soil.main(arguments) == 2
    results = folder / intake.RESULTS
    state = runner.read_state(results)["modules"]
    assert {k: v["status"] for k, v in state.items()} == {
        "good": "done",
        "few": "done",
        "bad": "failed",
        "silent": "failed",
        "tree": "blocked",
        "broken": "blocked",
    }
    assert state["good"]["settings"] == {"block": "plot"}
    page = (results / report.NAME).read_text(encoding="utf-8")
    for text in (
        "总和 36 &lt;b&gt;",
        "说明不了因果",
        "每组至少要 5 个样品",
        "第 3 行 &lt;坏了&gt;",
        "系统发育树",
    ):
        assert text in page
    assert "http" not in page

    ran = modules.log.read_text().split()
    soil.main(arguments)
    again = modules.log.read_text().split()[len(ran) :]
    assert sorted(again) == ["bad", "silent"]  # finished ones are reused, failed ones are tried again
    run = modules.root / "few/run.py"
    run.write_text(run.read_text() + "# changed\n")
    put(folder, soil__yaml="skip: [bad, silent]\nblock: 无\n")
    assert soil.main(arguments) == 0
    assert sorted(modules.log.read_text().split()[len(ran) + 2 :]) == ["few", "good"]
    put(folder, abundance__csv=ABUNDANCE.replace("7,8", "7,9"))
    assert soil.main(["report", str(folder)]) == 0
    assert "表格在分析之后改过" in (results / report.NAME).read_text(encoding="utf-8")
    put(folder, soil__yaml="skip: [good]\n")
    soil.main(arguments)
    assert not (results / "modules/good").exists()


def test_a_stopped_module_and_a_wrong_setting(tmp_path, modules, capsys):
    modules("slow", body="import time; time.sleep(30)")
    folder = put(tmp_path / "d", abundance__csv=ABUNDANCE, groups__csv=GROUPS)
    soil.main(["run", str(folder), "--modules", str(modules.root), "--minutes", "0.03"])
    assert "没有跑完" in runner.read_state(folder / intake.RESULTS)["modules"]["slow"]["error"]
    put(folder, soil__yaml="settings: {slow: {tpo: 3}}\n")
    assert soil.main(["check", str(folder), "--modules", str(modules.root)]) == 1
    assert "没有参数 tpo" in capsys.readouterr().out


def test_the_report_only_quotes_the_records(tmp_path):
    """Every sentence of a module's part of the page is in its summary.json, word for word."""
    folder = tmp_path / "d"
    folder.mkdir()
    for name in ("abundance", "groups", "taxonomy"):
        (folder / f"{name}.tsv").write_bytes((ROOT / f"example/{name}.tsv").read_bytes())
    assert soil.main(["run", str(folder)]) in (0, 2)
    results = folder / intake.RESULTS
    page = (results / report.NAME).read_text(encoding="utf-8")
    record = json.loads((results / "modules/composition/summary.json").read_text(encoding="utf-8"))
    part = re.search(r'<section class="card" id="composition">(.*?)</section>', page, re.S).group(1)
    items = re.findall(r"<li>([^<]+)</li>", part)
    assert items == [f["text"]["zh"] for f in record["findings"]] + [v["zh"] for v in record["limits"]]


def test_a_table_is_only_turned_round_when_most_of_it_says_so(tmp_path):
    """Two features that happen to be named like samples must not turn the table round."""
    rows = "id,run_1,run_2,run_3,run_4\nS-1,1,2,3,4\nS-2,5,6,7,8\nf3,9,10,11,12\nf4,1,1,1,1\nf5,2,2,2,2\n"
    found = read(put(tmp_path / "d", abundance__csv=rows, groups__csv=GROUPS))
    assert not any("每列一个样品" in c for c in found.changes)
    said = " ".join(found.problems)
    assert "run_1" in said and "没有一个样品名和分组表对得上" in said  # the columns are what to mend
    # A table that really is the wrong way round is still turned
    turned = "id,f1,f2\nS-1,1,5\nS-2,2,6\nS-3,3,7\nS-4,4,8\n"
    found = read(put(tmp_path / "e", abundance__csv=turned, groups__csv=GROUPS))
    assert not found.problems and any("每列一个样品" in c for c in found.changes)
    # Three samples, three features, and the names only match down: still turned
    small = "id,f1,f2,f3\nS-1,1,5,2\nS-2,2,6,3\nS-3,3,7,4\n"
    found = read(put(tmp_path / "f", abundance__csv=small, groups__csv=GROUPS))
    assert any("每列一个样品" in c for c in found.changes)


def test_every_shared_helper_counts_as_the_code_of_a_module(tmp_path, modules):
    """A module reads community/: a change there must make it run again, whichever file it is in."""
    folder = modules("one")
    probe = ROOT / "community/_probe_of_the_review.py"
    probe.write_text("VALUE = 1\n")
    try:
        before = runner.code_files(folder)
        assert probe in before
        key = runner.digest(before)
        probe.write_text("VALUE = 2\n")
        assert runner.digest(runner.code_files(folder)) != key
    finally:
        probe.unlink()


def test_a_copied_module_folder_is_refused_before_it_can_hide_the_original(tmp_path, modules, capsys):
    """Copying a module folder and forgetting the name inside makes two analyses with one title."""
    modules("one")
    copy = modules("two")
    text = (copy / "module.yaml").read_text().replace("name: two", "name: one")
    (copy / "module.yaml").write_text(text)
    folder = put(tmp_path / "p", abundance__csv=ABUNDANCE, groups__csv=GROUPS)
    assert soil.main(["run", str(folder), "--modules", str(modules.root)]) == 0
    said = capsys.readouterr().out
    assert "name 是 one，但文件夹叫 two" in said
    state = runner.read_state(folder / intake.RESULTS)
    assert state["modules"]["one"]["status"] == "done" and state["modules"]["two"]["status"] == "blocked"
    assert (folder / intake.RESULTS / "modules/one/summary.json").is_file()


def test_one_group_still_gets_a_description(tmp_path, modules, capsys):
    """A survey with no treatments: every sample is 'forest'. Describing it is still possible."""
    modules("one")
    groups = "sample,land_use,pH\nS-1,forest,6.1\nS-2,forest,6.2\nS-3,forest,6.3\nS-4,forest,6.4\n"
    folder = put(tmp_path / "p", abundance__csv=ABUNDANCE, groups__csv=groups)
    assert soil.main(["run", str(folder), "--modules", str(modules.root)]) == 0
    said = capsys.readouterr().out
    assert "用“land_use”这一列分组" in said and "只有一个组，不能做组间比较" in said
    state = runner.read_state(folder / intake.RESULTS)
    assert state["modules"]["one"]["status"] == "done"
    assert state["roles"]["group"] == "land_use"
