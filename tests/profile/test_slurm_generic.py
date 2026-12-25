import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest
import yaml

PROFILE = Path(__file__).resolve().parents[2] / "profiles/slurm-generic"


def executable(path, text):
    path.write_text("#!/usr/bin/env python3\n" + text)
    path.chmod(0o755)


def test_submit_passes_arguments_without_shell_and_logs_under_run(tmp_path):
    pytest.importorskip("snakemake.utils")
    binary = tmp_path / "bin"
    binary.mkdir()
    capture = tmp_path / "captured.json"
    executable(
        binary / "sbatch",
        'import json, os, sys\nopen(os.environ["CAPTURE"], "w").write(json.dumps(sys.argv[1:]))\nprint("123;cluster")\n',
    )
    script = tmp_path / "job with spaces.sh"
    props = {
        "rule": "test_rule",
        "threads": 3,
        "resources": {"mem_mb": 2400, "runtime": 31, "slurm_partition": "batch"},
    }
    script.write_text("#!/bin/sh\n# properties = " + json.dumps(props) + "\n")
    env = dict(os.environ, PATH=f'{binary}:{os.environ["PATH"]}', CAPTURE=str(capture))
    run = tmp_path / "run with spaces"
    run.mkdir()
    attempt = "a" * 32
    (run / ".writer").mkdir()
    (run / ".writer/owner.json").write_text(json.dumps({"attempt": attempt}))
    (run / "provenance/attempts" / attempt).mkdir(parents=True)
    (run / "provenance/run.json").write_text(json.dumps({"identity": "test-identity"}))
    (run / "provenance/attempts" / attempt / "effective-config.json").write_text("{}")
    result = subprocess.run(
        [sys.executable, str(PROFILE / "submit.py"), str(script)],
        cwd=run,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == "123"
    argv = json.loads(capture.read_text())
    assert argv[argv.index("--partition") + 1] == "batch"
    assert "--account" not in argv
    assert argv[argv.index("--cpus-per-task") + 1] == "3"
    assert argv[argv.index("--mem") + 1] == "2400"
    assert argv[argv.index("--time") + 1] == "31"
    assert argv[argv.index("--output") + 1] == str(run / "logs/scheduler/%j.log")
    assert argv[argv.index("--chdir") + 1] == str(run)
    archived = Path(argv[-1])
    assert archived != script and archived.read_bytes() == script.read_bytes()
    assert archived.stat().st_mode & 0o222 == 0
    receipt = json.loads((archived.parent / "receipt.json").read_text())
    assert receipt["state"] == "submitted" and receipt["job_id"] == "123"
    assert receipt["jobscript"]["sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert receipt["job_properties"] == props
    assert receipt["sbatch_argv"] == ["sbatch", *argv]
    assert receipt["run_identity"] == "test-identity" and receipt["attempt"] == attempt
    assert receipt["effective_config"]["sha256"] == hashlib.sha256(b"{}").hexdigest()


@pytest.mark.parametrize(
    ("output", "expected", "code"),
    [
        ("12|COMPLETED|0:0\n", "success", 0),
        ("12|COMPLETED|1:0\n", "failed", 0),
        ("12|RUNNING|0:0\n", "running", 0),
        ("12|OUT_OF_MEMORY|0:9\n", "failed", 0),
        ("12|CANCELLED+|0:15\n", "failed", 0),
        ("12.batch|COMPLETED|0:0\n", "", 1),
        ("12|UNKNOWN|0:0\n", "", 1),
        ("", "", 1),
    ],
)
def test_sacct_requires_matching_known_terminal_status(tmp_path, output, expected, code):
    executable(tmp_path / "sacct", 'import os, sys\nsys.stdout.write(os.environ["FAKE_STATUS"])\n')
    executable(tmp_path / "squeue", "import sys\nsys.exit(1)\n")  # not queued either
    env = dict(
        os.environ,
        PATH=f'{tmp_path}:{os.environ["PATH"]}',
        FAKE_STATUS=output,
        VIROSTACK_SACCT_RETRIES="1",
        VIROSTACK_SACCT_WAIT="0",
    )
    result = subprocess.run(
        ["bash", str(PROFILE / "status-sacct.sh"), "12"], env=env, text=True, capture_output=True
    )
    assert result.returncode == code
    assert result.stdout.strip() == expected


def fake_slurm(tmp_path, sacct_rows, squeue_state):
    """sacct answers from a list of outputs, one per call (the last repeats); squeue prints a state or fails."""
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps(sacct_rows))
    calls = tmp_path / "calls"
    executable(
        tmp_path / "sacct",
        "import json, os, sys\n"
        f"rows = json.load(open({str(rows)!r}))\n"
        f"calls = {str(calls)!r}\n"
        "n = len(open(calls).read()) if os.path.exists(calls) else 0\n"
        "open(calls, 'a').write('x')\n"
        "sys.stdout.write(rows[min(n, len(rows) - 1)])\n",
    )
    squeue = f"print({squeue_state!r})\n" if squeue_state else "import sys\nsys.exit(1)\n"
    executable(tmp_path / "squeue", squeue)
    env = dict(
        os.environ,
        PATH=f'{tmp_path}:{os.environ["PATH"]}',
        VIROSTACK_SACCT_RETRIES="3",
        VIROSTACK_SACCT_WAIT="0",
    )
    return env, calls


@pytest.mark.parametrize("state", ["PENDING", "RUNNING"])
def test_job_not_yet_in_sacct_but_queued_is_running(tmp_path, state):
    """A just-submitted job missing from sacct stopped the formal run's controller (2026-11-24)."""
    env, _ = fake_slurm(tmp_path, [""], state)
    result = subprocess.run(
        ["bash", str(PROFILE / "status-sacct.sh"), "12"], env=env, text=True, capture_output=True
    )
    assert (result.returncode, result.stdout.strip()) == (0, "running")


def test_job_appearing_in_sacct_after_a_retry_is_read(tmp_path):
    env, calls = fake_slurm(tmp_path, ["", "", "12|COMPLETED|0:0\n"], None)
    result = subprocess.run(
        ["bash", str(PROFILE / "status-sacct.sh"), "12"], env=env, text=True, capture_output=True
    )
    assert (result.returncode, result.stdout.strip()) == (0, "success")
    assert len(calls.read_text()) == 3


def test_job_unknown_to_sacct_and_squeue_after_retries_is_an_error(tmp_path):
    env, calls = fake_slurm(tmp_path, [""], None)
    result = subprocess.run(
        ["bash", str(PROFILE / "status-sacct.sh"), "12"], env=env, text=True, capture_output=True
    )
    assert result.returncode == 1 and result.stdout.strip() == ""
    assert "no matching allocation" in result.stderr
    assert len(calls.read_text()) == 4  # the first query and three retries


def test_sacct_command_failure_is_not_success(tmp_path):
    executable(tmp_path / "sacct", "import sys\nsys.exit(2)\n")
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}')
    result = subprocess.run(
        ["bash", str(PROFILE / "status-sacct.sh"), "12"], env=env, text=True, capture_output=True
    )
    assert result.returncode != 0 and result.stdout.strip() != "success"


def test_configure_quotes_adapter_path_and_refuses_overwrite(tmp_path):
    source = tmp_path / "source"
    for relative in (
        "profiles/slurm-generic/submit.py",
        "profiles/slurm-generic/status-sacct.sh",
        "profiles/slurm-generic/jobscript.sh",
        "workflow/scripts/control/__init__.py",
        "workflow/scripts/control/identity.py",
        "workflow/scripts/control/run_layout.py",
        "workflow/scripts/control/modules.py",
        "workflow/scripts/lib/atomic_json.py",
        "workflow/scripts/lib/content_hash.py",
        "workflow/scripts/control/errors.py",
        "workflow/scripts/control/release.py",
        "workflow/Snakefile",
        "scripts/pipeline.py",
    ):
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROFILE.parents[1] / relative, target)
    sys.path.insert(0, str(source / "workflow/scripts"))
    from control.release import create_release

    release = create_release(source, tmp_path / "release with spaces")
    adapter = release / "profiles/slurm-generic"
    out = tmp_path / "private profile"
    cmd = [
        sys.executable,
        str(PROFILE / "configure.py"),
        "--output",
        str(out),
        "--adapter-dir",
        str(adapter),
        "--partition",
        "cpu",
        "--account",
        "test",
        "--set-resource",
        "qc_reads:runtime=10",
        "--set-resource",
        "qc_reads:mem_mb=4000",
    ]
    configured = subprocess.run(cmd, capture_output=True, text=True)
    assert configured.returncode == 0, configured.stdout + configured.stderr
    config = yaml.safe_load((out / "config.yaml").read_text())
    assert shlex.split(config["cluster-generic-submit-cmd"]) == [sys.executable, str(adapter / "submit.py")]
    assert shlex.split(config["cluster-generic-status-cmd"]) == ["bash", str(adapter / "status-sacct.sh")]
    assert config["default-resources"]["slurm_partition"] == "'cpu'"
    assert config["set-resources"] == ["qc_reads:runtime=10", "qc_reads:mem_mb=4000"]
    assert config["jobscript"] == str(adapter / "jobscript.sh")
    binding = json.loads((out / "profile-binding.json").read_text())
    manifest = json.loads((release / "release.json").read_text())
    assert binding["release_id"] == manifest["release_id"]
    assert binding["release_root"] == str(release)
    assert binding["python"] == sys.executable
    assert binding["adapter_files"] == {
        f"profiles/slurm-generic/{name}": manifest["files"][f"profiles/slurm-generic/{name}"]
        for name in ("submit.py", "status-sacct.sh", "jobscript.sh")
    }
    assert "immediate-submit" not in config
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    (adapter / "submit.py").chmod(0o644)
    (adapter / "submit.py").write_text("altered")
    fresh = tmp_path / "second-profile"
    retry = [
        sys.executable,
        str(PROFILE / "configure.py"),
        "--output",
        str(fresh),
        "--adapter-dir",
        str(adapter),
    ]
    assert subprocess.run(retry, capture_output=True).returncode != 0
    assert not (fresh / "config.yaml").exists()


def test_configure_rejects_unfrozen_adapter(tmp_path):
    adapter = tmp_path / "profiles/slurm-generic"
    adapter.mkdir(parents=True)
    for name in ("submit.py", "status-sacct.sh"):
        (adapter / name).write_text("")
    out = tmp_path / "private"
    result = subprocess.run(
        [sys.executable, str(PROFILE / "configure.py"), "--output", str(out), "--adapter-dir", str(adapter)],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not (out / "config.yaml").exists()


def test_watchdog_template_renders_and_stops_only_its_command_group(tmp_path):
    template = (PROFILE / "jobscript.sh").read_text()
    binary = tmp_path / "bin"
    binary.mkdir()
    # The wrapper must wait for a launcher that starts after the old 0.5 s window.
    executable(
        binary / "setsid",
        "import os, sys, time\ntime.sleep(1.2)\nos.setsid()\nos.execv(sys.argv[1], sys.argv[1:])\n",
    )
    executable(
        binary / "ps",
        'import os, sys\nif "-L" in sys.argv: print("1\\n2\\n3")\nelse: print(os.getpgid(int(sys.argv[-1])))\n',
    )
    (tmp_path / "logs/scheduler").mkdir(parents=True)
    (tmp_path / "logs/scheduler/1.log").touch()
    job = tmp_path / "job.sh"
    job.write_text(template.format(properties="{}", exec_job="sleep 30"))
    syntax = subprocess.run(["bash", "-n", str(job)], capture_output=True)
    assert syntax.returncode == 0
    env = dict(
        os.environ,
        PATH=f'{binary}:{os.environ["PATH"]}',
        SLURM_JOB_ID="1",
        VIROME_THREAD_WARN="1",
        VIROME_THREAD_STOP="2",
        VIROME_THREAD_POLL_SECONDS="2",
    )
    sentinel = subprocess.Popen(["sleep", "30"])
    try:
        result = subprocess.run(
            ["bash", str(job)], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=12
        )
        assert result.returncode != 0
        assert "exceed stop threshold" in result.stderr
        assert sentinel.poll() is None
    finally:
        sentinel.terminate()
        sentinel.wait()


def test_fork_error_cancels_only_current_job_and_inspects_nodes(tmp_path):
    template = (PROFILE / "jobscript.sh").read_text()
    binary = tmp_path / "bin"
    binary.mkdir()
    executable(binary / "setsid", "import os, sys\nos.setsid()\nos.execv(sys.argv[1], sys.argv[1:])\n")
    executable(
        binary / "ps",
        'import os, sys\nif "-L" in sys.argv: print("1")\nelse: print(os.getpgid(int(sys.argv[-1])))\n',
    )
    executable(
        binary / "scancel",
        'import os, sys\nopen(os.environ["CANCEL_LOG"], "w").write(" ".join(sys.argv[1:]))\n',
    )
    executable(
        binary / "sinfo", 'import os, sys\nopen(os.environ["SINFO_LOG"], "w").write(" ".join(sys.argv[1:]))\n'
    )
    (tmp_path / "logs/scheduler").mkdir(parents=True)
    job = tmp_path / "job.sh"
    job.write_text(
        template.format(
            properties="{}", exec_job="printf 'fork: retry\\n' > logs/scheduler/123.log; sleep 30"
        )
    )
    env = dict(
        os.environ,
        PATH=f'{binary}:{os.environ["PATH"]}',
        SLURM_JOB_ID="123",
        CANCEL_LOG=str(tmp_path / "cancel"),
        SINFO_LOG=str(tmp_path / "sinfo"),
    )
    result = subprocess.run(
        ["bash", str(job)], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=12
    )
    assert result.returncode != 0
    assert (tmp_path / "cancel").read_text() == "-- 123"
    assert (tmp_path / "sinfo").read_text() == "-N"


def test_unverified_group_cancels_only_current_job_and_returns(tmp_path):
    template = (PROFILE / "jobscript.sh").read_text()
    binary = tmp_path / "bin"
    binary.mkdir()
    executable(binary / "setsid", "import os, sys\nos.setsid()\nos.execv(sys.argv[1], sys.argv[1:])\n")
    # Shell stubs: seven Python start-ups exceeded the time budget on a loaded machine.
    for name, body in (("ps", "echo 999999"), ("scancel", 'printf "%s" "$*" > "$CANCEL_LOG"')):
        (binary / name).write_text(f"#!/bin/sh\n{body}\n")
        (binary / name).chmod(0o755)
    (tmp_path / "logs/scheduler").mkdir(parents=True)
    job = tmp_path / "job.sh"
    job.write_text(template.format(properties="{}", exec_job="sleep 30"))
    env = dict(
        os.environ,
        PATH=f'{binary}:{os.environ["PATH"]}',
        SLURM_JOB_ID="123",
        CANCEL_LOG=str(tmp_path / "cancel"),
    )
    result = subprocess.run(
        ["bash", str(job)], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=25
    )
    assert result.returncode != 0
    assert "lacks a private process group" in result.stderr
    assert (tmp_path / "cancel").read_text() == "-- 123"


def test_submit_ambiguous_response_records_unknown_without_success(tmp_path):
    pytest.importorskip("snakemake.utils")
    binary = tmp_path / "bin"
    binary.mkdir()
    executable(binary / "sbatch", 'print("accepted maybe")\n')
    script = tmp_path / "job.sh"
    script.write_text(
        "#!/bin/sh\n# properties = " + json.dumps({"rule": "test", "threads": 1, "resources": {}}) + "\n"
    )
    run = tmp_path / "run"
    run.mkdir()
    attempt = "a" * 32
    (run / ".writer").mkdir()
    (run / ".writer/owner.json").write_text(json.dumps({"attempt": attempt}))
    (run / "provenance/attempts" / attempt).mkdir(parents=True)
    (run / "provenance/run.json").write_text(json.dumps({"identity": "test-identity"}))
    (run / "provenance/attempts" / attempt / "effective-config.json").write_text("{}")
    env = dict(os.environ, PATH=f'{binary}:{os.environ["PATH"]}')
    result = subprocess.run(
        [sys.executable, str(PROFILE / "submit.py"), str(script)],
        cwd=run,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0 and not result.stdout.strip()
    (receipt_path,) = (run / "provenance/submissions").glob("*/receipt.json")
    receipt = json.loads(receipt_path.read_text())
    assert receipt["state"] == "unknown" and "job_id" not in receipt
    assert receipt["sbatch_stdout"].strip() == "accepted maybe"
    assert Path(receipt["jobscript"]["path"]).read_bytes() == script.read_bytes()
