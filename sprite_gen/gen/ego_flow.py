# SPDX-License-Identifier: Apache-2.0
"""Google Flow transport through the ego-flow CLI and its ego-lite session."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from .base import EGO_FLOW_NOTICE_WORDS, PROVIDER_EGO_FLOW, provider_binary, provider_subprocess_env

if os.name == "posix":
    import fcntl

BINARY = PROVIDER_EGO_FLOW
BINARY_ENV = "SPRITE_GEN_EGO_FLOW_BIN"
DEFAULT_CONCURRENCY = 2
DEFAULT_STAGGER_MS = 10000
_BROWSER_BINARY = "ego-browser"
_BROWSER_ENV = "EGO_BROWSER_BIN"
_PROJECT_FLAGS = {"--project-id", "--new-project", "--project-title"}
_MANIFEST_PROJECT_KEYS = {"projectId", "newProject", "new_project", "projectTitle", "project_title"}
_AUTH_HINT = "请在 ego-lite 中完成 Google Flow 登录，再使用报告中的 TaskSpace ID 继续。"
_ACCESS_HINT = "Google Flow runs in ego-lite and uses Flow credits. Confirm the login and available credits in ego-lite."

Run = Callable[..., subprocess.CompletedProcess]


class EgoFlowError(SystemExit):
    """A CLI call or its output failed."""


def binary() -> str:
    named = os.environ.get(BINARY_ENV)
    if named:
        return provider_binary(named)
    found = shutil.which(BINARY)
    if found:
        return found
    source = Path(__file__).resolve().parents[3] / "ego-flow" / "bin" / "ego-flow.mjs"
    return str(source) if source.is_file() else BINARY


def _is_script(program: str) -> bool:
    return Path(program).suffix.lower() == ".mjs"


def is_available() -> tuple[bool, str]:
    """Check local prerequisites without launching a CLI or browser."""
    program = binary()
    if _is_script(program):
        if not Path(program).is_file():
            return False, f"{BINARY}: {program} ({BINARY_ENV})"
        if not shutil.which("node"):
            return False, f"{BINARY}: node is not on PATH"
    elif not shutil.which(program):
        return False, f"{BINARY}: CLI unavailable ({BINARY_ENV} or PATH)"
    browser = os.environ.get(_BROWSER_ENV) or _BROWSER_BINARY
    if not shutil.which(browser):
        return False, f"{BINARY}: {browser} unavailable ({_BROWSER_ENV} or PATH)"
    return True, _ACCESS_HINT


def _project_id() -> str | None:
    return (os.environ.get("SPRITE_GEN_EGO_FLOW_PROJECT_ID", "").strip()
            or os.environ.get("EGO_FLOW_PROJECT_ID", "").strip() or None)


def _manifest_selects_project(args: list[str]) -> bool:
    # Batch input may carry a project selection that should take precedence over an env default.
    if len(args) < 2 or args[0] != "batch":
        return False
    try:
        manifest = json.loads(Path(args[1]).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False  # The CLI owns diagnostics for an unreadable or malformed manifest.
    return isinstance(manifest, dict) and any(manifest.get(key) for key in _MANIFEST_PROJECT_KEYS)


def _settings_args(args: list[str]) -> list[str]:
    flags = {arg.partition("=")[0] for arg in args[1:] if arg.startswith("--")}
    settings = []
    project = _project_id()
    if (project and args and args[0] in {"image", "video", "batch", "status"}
            and not (_PROJECT_FLAGS & flags) and not _manifest_selects_project(args)):
        settings.extend(_option("--project-id", project))
    for flag, env_name in (("--space-id", "SPRITE_GEN_EGO_FLOW_SPACE_ID"),
                           ("--space-name", "SPRITE_GEN_EGO_FLOW_SPACE_NAME")):
        value = os.environ.get(env_name, "").strip()
        if value and flag not in flags:
            settings.extend(_option(flag, value))
    keep_space = os.environ.get("SPRITE_GEN_EGO_FLOW_KEEP_SPACE", "").strip().lower()
    if keep_space in {"1", "true", "yes"} and "--keep-space" not in flags:
        settings.append("--keep-space")
    if "--json" not in flags:
        settings.append("--json")
    return settings


@contextmanager
def _transport_lock():
    # Separate invocations may share a TaskSpace and its primary composer tab.
    path = Path(tempfile.gettempdir()) / "sprite-gen-ego-flow.lock"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def call(args: list[str], *, timeout: float, run: Run | None = None,
         use_lock: bool = True) -> subprocess.CompletedProcess:
    """Call ego-flow once, serializing access to the shared browser on POSIX."""
    program = binary()
    command = [provider_binary("node"), program] if _is_script(program) else [program]
    try:
        command += [*args, *_settings_args(args)]
        with _transport_lock() if use_lock and os.name == "posix" else nullcontext():
            if run is not None:
                return run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=provider_subprocess_env(), timeout=timeout, stdin=subprocess.DEVNULL)
            return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  env=provider_subprocess_env(), timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise EgoFlowError(f"{BINARY}: {args[0]} timed out after {timeout:g}s") from exc
    except FileNotFoundError as exc:
        raise EgoFlowError(f"{BINARY}: could not start {exc.filename or command[0]}; install ego-flow and Node.js, "
                           f"or set {BINARY_ENV} to the CLI path") from exc
    except OSError as exc:
        raise EgoFlowError(f"{BINARY}: {exc}") from exc


def _read_report(done: subprocess.CompletedProcess, what: str) -> dict[str, Any]:
    try:
        report = json.loads(done.stdout)
    except (ValueError, TypeError):
        report = None
    if done.returncode == 2 or (isinstance(report, dict) and report.get("authRequired")):
        space = report.get("spaceId") if isinstance(report, dict) else None
        info = f" (spaceId={space})" if space is not None else ""
        raise EgoFlowError(f"{BINARY}: {_AUTH_HINT}{info}")
    if not isinstance(report, dict):
        diagnostic = " ".join((done.stderr or done.stdout or "").split())[:400]
        raise EgoFlowError(f"{BINARY}: {what} returned invalid JSON (exit {done.returncode})"
                           + (f": {diagnostic}" if diagnostic else ""))
    return report


def _error_text(error: Any) -> str:
    if not isinstance(error, dict):
        return str(error or "")
    parts = [str(error[key]) for key in ("code", "browserCode", "message") if error.get(key)]
    if error.get("details"):
        parts.append(json.dumps(error["details"], ensure_ascii=False))
    return " ".join(parts)


def _ids(job: Mapping[str, Any], key: str) -> list[Any]:
    plural = job.get(key + "s")
    return plural if isinstance(plural, list) and plural else ([job[key]] if job.get(key) else [])


def _report_ids(report: Mapping[str, Any], jobs: Iterable[Mapping[str, Any]]) -> str:
    records = [report, *jobs]
    fields = [(key, report.get(key)) for key in ("projectId", "spaceId")]
    for key in ("workflowId", "mediaId"):
        ids = dict.fromkeys(str(value) for record in records for value in _ids(record, key) if value is not None)
        fields.append((key + "s", ", ".join(ids)))
    return " ".join(f"{key}={value}" for key, value in fields if value is not None and value != "")


def job_error(report: Mapping[str, Any], job: Mapping[str, Any]) -> str:
    """Describe a failed job with the IDs available for diagnosis."""
    error = _error_text(job.get("error") or report.get("error") or report.get("lifecycleError")) or "failed"
    details = _report_ids(report, [job])
    return f"{BINARY}: {job.get('id') or job.get('type') or 'job'}: {error}" + (f" ({details})" if details else "")


def _jobs(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    jobs = report.get("jobs")
    return [job for job in jobs if isinstance(job, dict)] if isinstance(jobs, list) else []


def _report_error(done: subprocess.CompletedProcess, what: str, report: Mapping[str, Any]) -> EgoFlowError:
    jobs = _jobs(report)
    errors = [_error_text(report.get(key)) for key in ("error", "lifecycleError")]
    errors += [_error_text(job.get("error")) for job in jobs]
    reason = "; ".join(dict.fromkeys(error for error in errors if error))
    reason = reason or (done.stderr or "").strip() or (f"exit {done.returncode}" if done.returncode else "invalid report")
    details = _report_ids(report, jobs)
    return EgoFlowError(f"{BINARY}: {what}: {reason}" + (f" ({details})" if details else ""))


def parse_report(done: subprocess.CompletedProcess, what: str) -> dict[str, Any]:
    """Read a successful CLI report, or raise with its failure details."""
    report = _read_report(done, what)
    if done.returncode or report.get("ok") is False:
        raise _report_error(done, what, report)
    return report


def job_metadata(report: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
    """Map CLI report fields to sprite-gen's provider metadata."""
    return {
        "provider": PROVIDER_EGO_FLOW,
        "model": job.get("model"),
        "project_id": report.get("projectId"),
        "space_id": report.get("spaceId"),
        "workflow_id": job.get("workflowId") or next(iter(_ids(job, "workflowId")), None),
        "media_id": job.get("mediaId") or next(iter(_ids(job, "mediaId")), None),
        "estimated_credits": job.get("estimatedCredits"),
        "auth_source": "ego-lite-login",
        "transport": "ego-flow-cli",
        "elapsed_seconds": (job.get("durationMs") or 0) / 1000,
    }


def _option(flag: str, value: Any) -> list[str]:
    if value is None:
        return []
    value = str(value)
    # ego-flow accepts the equals form for a value that starts with two hyphens.
    return [f"{flag}={value}"] if value.startswith("--") else [flag, value]


def _announce(label: str, *, model: str | None = None, settings: Iterable[str] = ()) -> None:
    model_prefix = f"{model} " if model else ""
    settings_text = ", ".join(settings)
    detail = f" ({settings_text})" if settings_text else ""
    print(f"[{label}] {BINARY}: {model_prefix}{EGO_FLOW_NOTICE_WORDS}{detail}", file=sys.stderr, flush=True)


def _run_single(what: str, *, prompt: str, out: Path | str, model: str, aspect: str,
                options: list[str], refs: Iterable[Path | str], timeout: float,
                run: Run | None, notice_settings: list[str]) -> tuple[bytes, dict[str, Any]]:
    path = Path(os.path.abspath(out))
    try:
        previous = path.stat()
    except FileNotFoundError:
        previous = None
    except OSError as exc:
        raise EgoFlowError(f"{BINARY}: {what}: {exc}") from exc
    args = [what, *_option("--prompt", prompt), "--out", str(path), "--model", model,
            "--aspect", aspect, "--count", "1", *options]
    for ref in refs:
        args += ["--ref", str(Path(ref).absolute())]
    _announce("gen" if what == "image" else what, model=model, settings=notice_settings)
    report = parse_report(call(args, timeout=timeout, run=run), what)
    jobs = _jobs(report)
    if len(jobs) != 1 or jobs[0].get("status", "done") != "done":
        raise EgoFlowError(f"{BINARY}: {what}: expected one completed job")
    job = jobs[0]
    outputs = job.get("outputs")
    if outputs is not None:
        expected = os.path.normcase(path)
        if not isinstance(outputs, list) or not any(isinstance(output, str) and os.path.normcase(output) == expected
                                                     for output in outputs):
            raise EgoFlowError(f"{job_error(report, job)}: expected output at {path}")
    try:
        with path.open("rb") as handle:
            current = os.fstat(handle.fileno())
            data = handle.read()
    except OSError as exc:
        raise EgoFlowError(f"{job_error(report, job)}: {exc}") from exc
    if (previous is not None and os.path.samestat(previous, current)
            and previous.st_mtime_ns == current.st_mtime_ns and previous.st_size == current.st_size):
        raise EgoFlowError(f"{job_error(report, job)}: output was not replaced at {path}")
    if not data:
        raise EgoFlowError(f"{job_error(report, job)}: empty output at {path}")
    return data, job_metadata(report, job)


def run_image(*, prompt: str, out: Path | str, model: str, aspect: str, thinking: str | None = None,
              refs: Iterable[Path | str] = (), timeout: float = 600,
              run: Run | None = None) -> tuple[bytes, dict[str, Any]]:
    notice_settings = [f"aspect={aspect}"]
    if thinking is not None:
        notice_settings.append(f"thinking={thinking}")
    return _run_single("image", prompt=prompt, out=out, model=model, aspect=aspect,
                       options=_option("--thinking", thinking), refs=refs, timeout=timeout, run=run,
                       notice_settings=notice_settings)


def run_video(*, prompt: str, out: Path | str, model: str, aspect: str, duration: int,
              resolution: str | None = None, start_frame: Path | str | None = None,
              end_frame: Path | str | None = None, refs: Iterable[Path | str] = (),
              timeout: float = 1800, run: Run | None = None) -> tuple[bytes, dict[str, Any]]:
    notice_settings = [f"{duration}s", f"aspect={aspect}"]
    if resolution is not None:
        notice_settings.append(f"resolution={resolution}")
    options = [*_option("--duration", duration), *_option("--resolution", resolution)]
    for flag, frame in (("--start-frame", start_frame), ("--end-frame", end_frame)):
        if frame is not None:
            options += [flag, str(Path(frame).absolute())]
    return _run_single("video", prompt=prompt, out=out, model=model, aspect=aspect, options=options,
                       refs=refs, timeout=timeout, run=run, notice_settings=notice_settings)


def _absolute_manifest_path(value: Any) -> Any:
    if isinstance(value, (str, Path)) and str(value):
        path = os.path.abspath(value)
        return path + os.sep if str(value).endswith(os.sep) and not path.endswith(os.sep) else path
    return value


def _manifest_task(task: Mapping[str, Any]) -> dict[str, Any]:
    # ego-flow resolves relative paths against the manifest's directory.
    resolved = dict(task)
    for key in ("out", "startFrame", "endFrame", "ref", "refs"):
        if key in resolved:
            value = resolved[key]
            resolved[key] = ([_absolute_manifest_path(path) for path in value] if isinstance(value, (list, tuple))
                             else _absolute_manifest_path(value))
    return resolved


def run_batch(tasks: Iterable[Mapping[str, Any]], *, concurrency: int = DEFAULT_CONCURRENCY,
              stagger_ms: int = DEFAULT_STAGGER_MS,
              project_title: str | None = None, timeout: float = 3600, run: Run | None = None) -> dict[str, Any]:
    """Run one manifest and preserve a complete report containing per-job failures."""
    manifest: dict[str, Any] = {"tasks": [_manifest_task(task) for task in tasks]}
    if project_title is not None and not _project_id():
        manifest["projectTitle"] = project_title
    try:
        with tempfile.TemporaryDirectory(prefix="sprite-gen-ego-flow-") as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            _announce("batch")
            done = call(["batch", str(path), "--concurrency", str(concurrency), "--stagger-ms", str(stagger_ms)],
                        timeout=timeout, run=run)
    except OSError as exc:
        raise EgoFlowError(f"{BINARY}: batch: {exc}") from exc
    report = _read_report(done, "batch")
    jobs = _jobs(report)
    raw_jobs = report.get("jobs")
    complete = (isinstance(raw_jobs, list) and len(jobs) == len(raw_jobs) == len(manifest["tasks"])
                and all(isinstance(job.get("id"), str) and isinstance(job.get("status"), str) for job in jobs))
    if report.get("error"):
        raise _report_error(done, "batch", report)
    if complete and jobs:
        if done.returncode == 0 and report.get("ok") is not False:
            return report
        if done.returncode == 1 and (report.get("lifecycleError") or any(job.get("status") == "failed" for job in jobs)):
            return report
    raise _report_error(done, "batch", report)
