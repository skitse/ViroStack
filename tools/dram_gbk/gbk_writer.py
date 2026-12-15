# SPDX-License-Identifier: GPL-3.0-only
# Modified GenBank exporter derived from DRAM 1.4.6, see README.md.
"""将分开的 GFF 和 FASTA 按原始记录顺序整理成 GenBank 文件。

主进程只建一次临时索引，负责写入并发布最终文件。
子进程只读索引，各自处理一批记录。这里不改调用者的全局进程设置。
"""

from __future__ import annotations

import io
import logging
import multiprocessing as mp
import os
import sqlite3
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager, suppress
from pathlib import Path

LOG = logging.getLogger(__name__)
BATCH_RECORDS = 128
BATCH_BYTES = 2 * 1024 * 1024
AUTO_MIN_RECORDS = 16000
AUTO_CAP = 2


def _positive(value, name):
    try:
        number = int(str(value))
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if number < 1:
        raise ValueError(f"{name} must be a positive integer")
    return number


def worker_count(records, threads=None):
    """线程参数和调度器分配量都是上限。手动指定工作进程数也受这两个上限约束。"""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    limits = [available, max(1, (records + BATCH_RECORDS - 1) // BATCH_RECORDS)]
    if threads is not None:
        limits.append(_positive(threads, "threads"))
    if "SLURM_CPUS_PER_TASK" in os.environ:
        limits.append(_positive(os.environ["SLURM_CPUS_PER_TASK"], "SLURM_CPUS_PER_TASK"))
    if os.name == "nt":
        limits.append(61)
    requested = os.getenv("GBK_WRITERS", "auto").strip().lower()
    if requested == "auto":
        if records < AUTO_MIN_RECORDS or threads is None:
            return 1
        requested = AUTO_CAP
    if mp.current_process().daemon:
        LOG.warning("Daemon process: using serial export")
        return 1
    return min(_positive(requested, "GBK_WRITERS"), *limits)


def _fasta(path):
    """逐条读取普通文本 FASTA，支持一条记录分为多行。"""
    key = None
    parts = []
    with open(path, encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if key is not None:
                    if not parts:
                        raise ValueError(f"Empty FASTA record: {key}")
                    yield key, "".join(parts)
                header = line[1:].split(maxsplit=1)
                if not header:
                    raise ValueError(f"Missing FASTA ID at line {number}")
                key, parts = header[0], []
            elif key is None:
                raise ValueError(f"Missing FASTA header at line {number}")
            else:
                parts.append(line)
    if key is not None:
        if not parts:
            raise ValueError(f"Empty FASTA record: {key}")
        yield key, "".join(parts)


def _features(path):
    with open(path, encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            if line.startswith("##FASTA"):
                raise ValueError("Expected a separate FASTA file")
            if line.startswith("#") or not line.strip():
                continue
            key = line.partition("\t")[0]
            if not key or line.count("\t") != 8:
                raise ValueError(f"Invalid GFF at line {number}")
            yield key, line.rstrip("\n")


def _index(db_path, gff, proteins):
    """建立磁盘索引。启动子进程前先关闭写连接。"""
    with closing(sqlite3.connect(db_path)) as db:
        db.executescript("""
            CREATE TABLE feature (name TEXT NOT NULL, line TEXT NOT NULL);
            CREATE TABLE protein (name TEXT PRIMARY KEY, seq TEXT NOT NULL) WITHOUT ROWID;
        """)
        db.executemany("INSERT INTO feature VALUES (?,?)", _features(gff))
        db.execute("CREATE INDEX by_name ON feature(name)")
        keys = {row[0] for row in db.execute("SELECT DISTINCT name FROM feature")}
        if not keys:
            raise ValueError("Empty GFF")
        try:
            db.executemany("INSERT INTO protein VALUES (?,?)", _fasta(proteins))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Duplicate protein ID") from exc
        db.commit()
    return keys


def _batches(path, keys):
    """按 FASTA 顺序组批。没有对应 GFF 注释的记录沿用原版规则跳过。"""
    remaining = keys.copy()
    batch, size = [], 0
    for key, sequence in _fasta(path):
        if key not in keys:
            continue
        if key not in remaining:
            raise ValueError(f"Duplicate FASTA identifier: {key}")
        remaining.remove(key)
        if batch and (len(batch) >= BATCH_RECORDS or size + len(sequence) > BATCH_BYTES):
            yield batch
            batch, size = [], 0
        batch.append((key, sequence))
        size += len(sequence)
    if remaining:
        raise ValueError(f"Missing FASTA records: {len(remaining)}")
    if batch:
        yield batch


def _render(uri, batch, date):
    """每个任务只传当前批次、只读索引地址和日期，避免反复复制全套索引。"""
    from skbio import Sequence
    from skbio.io import read

    text = io.StringIO()
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for key, bases in batch:
            rows = db.execute("SELECT line FROM feature WHERE name=? ORDER BY rowid", (key,))
            gff = "\n".join(row[0] for row in rows)
            block = io.StringIO(f"##gff-version 3\n{gff}\n##FASTA\n>{key}\n{bases}\n")
            seq = read(block, format="gff3", into=Sequence, seq_num=1)
            if seq.metadata["id"] != key:
                raise ValueError(f"Record ID mismatch: {key}")
            seq.metadata["LOCUS"] = {
                "locus_name": key,
                "size": len(seq),
                "unit": "bp",
                "mol_type": "DNA",
                "shape": "linear",
                "division": "ENV",
                "date": date,
            }
            meta = seq.interval_metadata
            for feature in meta.query([(meta.lower_bound, meta.upper_bound)]):
                fields = feature.metadata
                fields["gene"] = fields["ID"]
                match = db.execute("SELECT seq FROM protein WHERE name=?", (fields["ID"],)).fetchone()
                if match is not None:
                    fields["translation"] = Sequence(match[0])
            seq.write(text, format="genbank")
    return text.getvalue()


def _write(out, uri, batches, date, workers):
    if workers == 1:
        for batch in batches:
            out.write(_render(uri, batch, date))
        return

    # spawn 从新解释器启动，避免直接复制已有线程的父进程。
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_render, uri, batch, date))
            # 只允许有限批次等待写入。即使后面的批次更早完成，也先写队首。
            if len(pending) >= workers * 2:
                out.write(pending.popleft().result())
        for task in pending:
            out.write(task.result())


@contextmanager
def _destination(path):
    if path is None:
        yield io.StringIO()
        return
    target = Path(path)
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False)
    try:
        with out:
            yield out
        os.replace(out.name, target)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(out.name)


def make_gbk_from_gff_and_fasta(
    gff_loc="genes.gff",
    fasta_loc="scaffolds.fna",
    faa_loc="genes.faa",
    output_gbk=None,
    *,
    threads=None,
):
    """返回字符串或写入完整文件。仅进程池中断时用单进程重试一次。"""
    date = time.strftime("%d-%b-%Y").upper()
    with tempfile.TemporaryDirectory(prefix="gbk-") as tmp:
        db_path = Path(tmp).resolve() / "index.db"
        keys = _index(db_path, gff_loc, faa_loc)
        uri = db_path.as_uri() + "?mode=ro&immutable=1"
        workers = worker_count(len(keys), threads)
        LOG.info("GBK export: %d records, %d worker(s)", len(keys), workers)
        with _destination(output_gbk) as out:
            try:
                _write(out, uri, _batches(fasta_loc, keys), date, workers)
            except BrokenProcessPool:
                if workers == 1:
                    raise
                LOG.warning("Worker pool failed; restarting GBK export serially", exc_info=True)
                out.seek(0)
                out.truncate()
                _write(out, uri, _batches(fasta_loc, keys), date, 1)
            if output_gbk is None:
                return out.getvalue()
    return None
