"""Offline synthetic regression. Pass the original DRAM v1.4.6 source file as the only argument."""

import ast
import importlib
import io
import os
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from build_copy import NAME, build


def reference(path, stack):
    import pandas as pd
    from skbio import Sequence
    from skbio.io import read, write

    def managed_open(*args, **kwargs):
        return stack.enter_context(open(*args, **kwargs))

    ns = dict(
        pd=pd,
        io=io,
        time=time,
        read_sequence=read,
        write_sequence=write,
        Sequence=Sequence,
        open=managed_open,
    )
    tree = ast.parse(path.read_bytes())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == NAME)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[NAME]


class ExportTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        target = root / "gbk_review"
        build(SOURCE, target)
        stack.enter_context(patch.object(sys, "path", [str(root), *sys.path]))
        self.addCleanup(sys.modules.pop, "gbk_review", None)
        self.addCleanup(sys.modules.pop, "gbk_review.gbk_writer", None)
        self.writer = importlib.import_module("gbk_review.gbk_writer")
        self.export = getattr(self.writer, NAME)
        self.reference = reference(SOURCE, stack)
        self.out = root / "output.gbk"
        self.gff, self.fa, self.aa = (root / file for file in ("x.gff", "x.fa", "x.faa"))
        self.args = [str(p) for p in (self.gff, self.fa, self.aa)]
        self.gff.write_text(
            "##gff-version 3\n"
            + "".join(f"r{i}\tdummy\tCDS\t1\t3\t.\t+\t0\tID=item{i}\n" for i in range(257))
        )
        self.fa.write_text(">extra\nNNN\n" + "".join(f">r{i} description\nNNNNNN\n" for i in range(257)))
        self.aa.write_text("".join(f">item{i}\nX\n" for i in range(257)))

    def test_order_and_content(self):
        expected = self.reference(*self.args)
        self.assertEqual(self.export(*self.args), expected)
        self.export(*self.args, self.out)
        self.assertEqual(self.out.read_text(), expected)
        header, *rows = self.gff.read_text().splitlines(keepends=True)
        self.gff.write_text(header + "".join(reversed(rows)))
        self.assertEqual(self.export(*self.args), expected)

    def test_failure_preserves_previous_export(self):
        self.out.write_bytes(b"prior")
        self.fa.write_text(">r0\nNNNNNN\n")
        with self.assertRaises(ValueError):
            self.export(*self.args, self.out)
        self.assertEqual(self.out.read_bytes(), b"prior")

    def test_reject_unknown_source_and_existing_destination(self):
        with self.assertRaises(ValueError):
            build(self.fa, self.out)
        with self.assertRaises(FileExistsError):
            build(SOURCE, self.fa.parent)

    def test_parallel_with_active_thread(self):
        from threading import Event, Thread
        from concurrent.futures.process import BrokenProcessPool

        expected = self.reference(*self.args)
        stop = Event()
        thread = Thread(target=stop.wait)
        thread.start()
        try:
            with patch.dict(os.environ, GBK_WRITERS="2", SLURM_CPUS_PER_TASK="2"):
                self.assertEqual(self.writer.worker_count(257, 2), 2)
                with self.assertNoLogs(self.writer.LOG, "WARNING"):
                    self.export(*self.args, self.out, threads=2)
                self.assertEqual(self.out.read_text(), expected)
                real_write = self.writer._write

                def fail_pool(out, uri, batches, date, workers):
                    if workers > 1:
                        out.write("partial")
                        raise BrokenProcessPool("simulated")
                    return real_write(out, uri, batches, date, workers)

                with (
                    patch.object(self.writer, "_write", fail_pool),
                    self.assertLogs(self.writer.LOG, "WARNING"),
                ):
                    self.export(*self.args, self.out, threads=2)
                self.assertEqual(self.out.read_text(), expected)
        finally:
            stop.set()
            thread.join()

    def test_limits(self):
        with patch.dict(os.environ, GBK_WRITERS="auto", SLURM_CPUS_PER_TASK="2"):
            self.assertEqual(self.writer.worker_count(299, 96), 1)
            self.assertEqual(self.writer.worker_count(32000, 96), 2)
            self.assertEqual(self.writer.worker_count(32000, 1), 1)
            os.environ["GBK_WRITERS"] = "8"
            self.assertEqual(self.writer.worker_count(32000, 96), 2)


if __name__ == "__main__":
    SOURCE = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
