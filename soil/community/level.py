"""Samples to be compared at one sequencing depth, and what the reader has to know about that."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import community as c
from community import depth
from community.text import both, quoted, some


@dataclass
class Level:
    """``abundance`` holds the samples that take part, as they were read; ``reads`` is None without counts."""

    abundance: pd.DataFrame
    reads: int | None
    shallow: list[str] = field(default_factory=list)
    notes: list[dict[str, str]] = field(default_factory=list)


def level(abundance: pd.DataFrame, labels: pd.Series | None, wanted: int | None, counts: bool) -> Level:
    """The depth at which to compare (``wanted`` or that of the shallowest usable sample) and who reaches it."""
    if not counts:
        if wanted is not None:
            raise c.TableError("depth needs read counts, and this table holds fractions or normalised values")
        note = both(
            "输入不是 reads 数，没法把测序深度拉平。测得深的样品会显得种类更多，如果各组的测序深度不同，"
            "这里看到的差别可能就来自测序深度。最好提供原始计数表。",
            "The input is not read counts, so sequencing depth could not be levelled. Deeper samples show more taxa; "
            "if the groups were sequenced to different depths, what is seen here may come from that. Provide the "
            "table of raw counts.",
        )
        return Level(abundance, None, notes=[note])
    totals = abundance.sum()
    reads, shallow = depth.common_depth(totals, wanted, labels)
    kept, notes = abundance.drop(columns=shallow), []
    if shallow:
        reason, reason_en = "同组中位数的十分之一", "a tenth of the median of their group"
        if labels is None:
            reason, reason_en = "中位数的十分之一", "a tenth of the median"
        if wanted is not None:
            reason, reason_en = "你设定的深度", "the depth you set"
        listed = [f"{quoted(name)}（{int(totals[name]):,}）" for name in shallow]
        listed_en = [f"{quoted(name, zh=False)} ({int(totals[name]):,})" for name in shallow]
        notes.append(
            both(
                f"{len(shallow)} 个样品的 reads 太少，不到{reason}，没有参加：{some(listed)}。"
                "它们可能是建库失败，建议重测。",
                f"{len(shallow)} samples have fewer reads than {reason_en} and were left out: "
                f"{some(listed_en, zh=False)}. Their libraries may have failed; consider sequencing them again.",
            )
        )
    usual = float(totals[kept.columns].median())
    if reads < depth.LOW_SHARE * usual:
        notes.append(
            both(
                f"样品的测序深度差得很大：为了公平，每个样品都只用 {reads:,} 条 reads，而中位数是 {usual:,.0f} 条，"
                "少见的类群看不到。如果只有几个样品特别浅，可以用 --set depth=N 提高深度、舍去它们，再看结论变不变。",
                f"Depth differs widely between samples: for fairness only {reads:,} reads of each were used, while the "
                f"median is {usual:,.0f}, so rare taxa stay unseen. If only a few samples are that shallow, raise the "
                "depth with --set depth=N, which leaves them out, and see whether the conclusions hold.",
            )
        )
    if totals.nunique() == 1 and len(totals) > 2:
        notes.append(
            both(
                "每个样品的总数都一样，这张表像是已经稀释或标准化过。如果是标准化后取整的，这里的结果不可信，"
                "请换成原始计数表。",
                "Every sample has the same total: the table looks rarefied or normalised already. If it was "
                "normalised and rounded, these results are not reliable; use the raw counts.",
            )
        )
    return Level(kept, reads, shallow, notes)
