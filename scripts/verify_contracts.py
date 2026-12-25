#!/usr/bin/env python3
"""Read-only validation of declared products and compatible historical results."""

import csv
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from lib.content_hash import file_sha256  # noqa: E402
from lib.contracts import validate_run_products  # noqa: E402
from verification import legacy  # noqa: E402
from verification.legacy import CHECKS, CONTRACTS, FAIL  # noqa: E402, F401


def imported_digest_errors(run: Path, files: Iterable[Path], digests: object) -> list[tuple[str, str]]:
    relative = {item.relative_to(run).as_posix(): item for item in files}
    if not isinstance(digests, dict) or set(digests) != set(relative):
        return [("", "Imported product needs a digest for every bound file")]
    return [
        (name, "Imported product digest differs")
        for name, file in relative.items()
        if file_sha256(file) != digests[name]
    ]


def build_report(
    run_dir: str | Path, tolerance: float = legacy.TPM_TOLERANCE, *, require_product_receipts: bool = False
) -> dict:
    run = Path(run_dir).resolve()
    try:
        results = list(validate_run_products(run, ROOT / "schemas"))
    except (OSError, ValueError, csv.Error) as exc:
        results = [("manifest", run / "provenance/contracts.json", str(exc), (), None, {})]
    native_files = {
        file.relative_to(run).as_posix()
        for _, _, error, files, origin, _ in results
        if not error and origin == "this_run"
        for file in files
    }
    report = legacy.build_report(
        run,
        tolerance,
        require_product_receipts=require_product_receipts,
        required_results=native_files,
    )
    if results:
        report["contract_titles"] = {"typed_products": "Versioned products"}
    for name, path, error, files, origin, digests in results:
        issues = [(str(path), error)] if error else []
        if require_product_receipts and origin == "imported" and not issues:
            try:
                issues = imported_digest_errors(run, files, digests)
            except (OSError, ValueError) as exc:
                issues = [(str(path), str(exc))]
        state = legacy.FAIL if issues else legacy.PASS
        item = {
            "contract": "typed_products",
            "check": name,
            "result": state,
            "detail": "declared product verification failed" if issues else "declared contract verified",
        }
        if issues:
            item["failures"] = [{"file": file, "reason": reason} for file, reason in issues]
        report["checks"].append(item)
        report["summary"][state] += 1
    return report


def main(argv: list[str] | None = None) -> int:
    return legacy.main(argv, reporter=build_report)


if __name__ == "__main__":
    raise SystemExit(main())
