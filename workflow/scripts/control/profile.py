"""Bind the cluster-generic adapter to the exact immutable execution release."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import yaml

from control.identity import IdentityError, file_hash
from control.release import verify_release

ADAPTERS = {
    "profiles/slurm-generic/submit.py",
    "profiles/slurm-generic/status-sacct.sh",
    "profiles/slurm-generic/jobscript.sh",
}


def adapter_commands(python: str | Path, release: str | Path) -> tuple[str, str, str]:
    release = Path(release)
    submit = shlex.join([str(python), str(release / "profiles/slurm-generic/submit.py")])
    status = shlex.join(["bash", str(release / "profiles/slurm-generic/status-sacct.sh")])
    return submit, status, str(release / "profiles/slurm-generic/jobscript.sh")


def verify_profile(profile: str | Path, release: str | Path) -> bool:
    """Whether the profile is a cluster-generic one bound to ``release``; PRF001/PRF003 when it is broken."""
    profile = Path(profile).resolve()
    config_path = profile / "config.yaml" if profile.is_dir() else profile
    try:
        config = yaml.safe_load(config_path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise IdentityError(f"Cannot read execution profile: {config_path}", code="PRF001") from exc
    if not isinstance(config, dict):
        raise IdentityError("Execution profile must be a mapping", code="PRF001")
    if config.get("executor") != "cluster-generic":
        return False
    if config_path.name != "config.yaml":
        raise IdentityError("Bound cluster-generic profile must be config.yaml", code="PRF003")
    binding = _binding(config_path.parent)
    release = Path(release).resolve()
    _check_binding(binding, release)
    submit, status, jobscript = adapter_commands(binding["python"], release)
    if (
        config.get("cluster-generic-submit-cmd") != submit
        or config.get("cluster-generic-status-cmd") != status
        or config.get("cluster-generic-cancel-cmd") != "scancel"
        or config.get("jobscript") != jobscript
    ):
        raise IdentityError("Cluster-generic commands differ from the bound adapter", code="PRF003")
    return True


def _binding(directory: Path) -> dict:
    try:
        return json.loads((directory / "profile-binding.json").read_text())
    except (OSError, ValueError) as exc:
        raise IdentityError(
            "Cluster-generic profile is missing a valid release binding", code="PRF003"
        ) from exc


def _check_binding(binding: dict, release: Path) -> None:
    """The binding names this release, its adapter files unchanged, and an absolute Python."""
    record = verify_release(release)
    if (
        binding.get("schema_version") != 1
        or binding.get("release_root") != str(release)
        or binding.get("release_id") != record["release_id"]
    ):
        raise IdentityError(
            "Cluster-generic profile is bound to a different release; generate a profile for this release",
            code="PRF003",
        )
    assets = binding.get("adapter_files", {})
    if not isinstance(assets, dict) or set(assets) != ADAPTERS:
        raise IdentityError("Invalid cluster-generic adapter binding", code="PRF003")
    for relative, expected in assets.items():
        if record["files"].get(relative) != expected or file_hash(release / relative) != expected:
            raise IdentityError(f"Cluster-generic adapter differs from release: {relative}", code="PRF003")
    python = binding.get("python")
    if not isinstance(python, str) or not Path(python).is_absolute():
        raise IdentityError("Cluster-generic profile needs an absolute controller Python", code="PRF003")


def verify_effective_adapters(
    release: str | Path, effective: Any, effective_jobscript: str | Path | None
) -> None:
    """At controller start: the cluster-generic settings Snakemake actually merged use this release's adapters."""
    release = Path(release).resolve()
    submit_cmd = getattr(effective, "submit_cmd", None) or ""
    try:
        python = shlex.split(submit_cmd)[0]
    except (ValueError, IndexError):
        python = ""
    submit, status, jobscript = adapter_commands(python, release)
    if (
        submit_cmd != submit
        or getattr(effective, "status_cmd", None) != status
        or getattr(effective, "cancel_cmd", None) != "scancel"
        or str(effective_jobscript) != jobscript
    ):
        raise IdentityError(
            "Cluster-generic submit/status/jobscript settings are not this release's adapters; "
            "generate a profile for this release",
            code="PRF003",
        )
