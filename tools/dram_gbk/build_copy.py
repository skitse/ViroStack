"""Build a review copy of a pinned export function. Never edit the installed package."""

import argparse
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA256 = "6c154cae23075cb68c4b4debcc83ed11f7af8b68600fa0a56c8eec622516ed00"
NAME = "make_gbk_from_gff_and_fasta"


def build(source, target):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected unmodified DRAM v1.4.6 annotate_bins.py (LF)")
    text = raw.decode()
    original = next(
        node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == NAME
    )
    # Keep the entry point available to callers importing it from annotate_bins.
    updated = text.replace(ast.get_source_segment(text, original), "", 1)
    updated = updated.replace(
        "from mag_annotator.utils import (",
        f"from .gbk_writer import {NAME}\nfrom mag_annotator.utils import (",
        1,
    )
    pattern = "renamed_gffs, renamed_scaffolds, annotated_faa, current_gbk"
    if updated.count(pattern) != 1:
        raise ValueError("Unexpected GBK call site")
    updated = updated.replace(pattern, pattern + ", threads=threads")
    compile(updated, "annotate_bins.py", "exec")
    writer = (HERE / "gbk_writer.py").read_bytes()
    compile(writer, "gbk_writer.py", "exec")
    target.mkdir()
    (target / "gbk_writer.py").write_bytes(writer)
    (target / "annotate_bins.py").write_bytes(updated.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path, help="new directory for the two review files")
    args = parser.parse_args()
    build(args.source, args.target)
