"""Start the sandbox runner in a fresh, isolated interpreter and collect its report."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

RUN_TIMEOUT_SECONDS = 25
MAX_DIAGNOSTIC_CHARACTERS = 800
MAX_CONCURRENT_RUNS = 2

# Directories of the operating system the interpreter needs. On current
# distributions all but the first are symbolic links into it.
SYSTEM_DIRECTORIES = ("/usr", "/lib", "/lib64", "/bin", "/sbin")

# choom, part of util-linux, sets the out-of-memory score of a process and
# then turns into the command it was given. With the highest score, the code
# is what the kernel stops when memory runs out, not the service.
OOM_SCORE_TOOL = "/usr/bin/choom"
FIRST_TO_STOP_OOM_SCORE = "1000"

# The kernel ends code that exceeds its memory or processor-time limit with one
# of these signals. A process ended by a signal reports the negated signal
# number, and the sandbox wrapper, which passes its child's fate on as a shell
# would, 128 plus it.
LIMIT_SIGNALS = (signal.SIGKILL, signal.SIGXCPU)
STOPPED_BY_KERNEL_CODES = frozenset(
    code for limit_signal in LIMIT_SIGNALS for code in (-limit_signal, 128 + limit_signal)
)
STOPPED_BY_KERNEL_MESSAGE = (
    "the code was stopped because it used too much memory or processor time. "
    "Work on less data at once and let pandas or numpy do the looping."
)


def failure(message: str) -> dict:
    """Build the report for a run that produced none.

    Args:
        message: What went wrong.

    Returns:
        A report with only ``error`` set.
    """
    return {"output": "", "value": None, "views": [], "error": message}


def interpreter_program() -> str:
    """Locate the interpreter's program file itself.

    An environment's ``python`` is a chain of symbolic links into the
    interpreter's installation. Inside the sandbox only real directories are
    visible, so the child is started from the file at the end of that chain and
    finds the environment's packages through its import path.

    Returns:
        The path of the program with every symbolic link followed.
    """
    return str(Path(sys.executable).resolve())


def import_paths() -> list[str]:
    """List the directories the isolated interpreter imports from, besides its own library.

    The list is built from where packages are installed, not from ``sys.path``,
    which at run time also holds directories such as the one the service was
    started from.

    Returns:
        The environment's package directories and the directory holding this
        package, with every symbolic link followed, each once.
    """
    package_root = Path(__file__).resolve().parents[2]
    candidates = [sysconfig.get_path("purelib"), sysconfig.get_path("platlib"), package_root]
    return list(dict.fromkeys(str(Path(candidate).resolve()) for candidate in candidates))


def interpreter_directories() -> list[Path]:
    """List the directories outside the operating system that the interpreter reads.

    Returns:
        The interpreter's installation and its import directories, with every
        symbolic link followed and without those that lie inside another one.
    """
    covered = [Path(system_directory) for system_directory in SYSTEM_DIRECTORIES]
    candidates = {Path(sys.base_prefix).resolve(), *(Path(path) for path in import_paths())}
    kept: list[Path] = []
    # Sorted, a directory comes before everything inside it.
    for directory in sorted(candidates):
        if directory.is_dir() and not any(directory.is_relative_to(parent) for parent in [*covered, *kept]):
            kept.append(directory)
    return kept


def isolation_command(wrapper: Path, directory: Path, corpora_dir: Path) -> list[str]:
    """Build the bubblewrap command that hides the machine from model-written code."""
    command = [OOM_SCORE_TOOL, "-n", FIRST_TO_STOP_OOM_SCORE, "--", str(wrapper)]
    command += ["--unshare-all", "--unshare-user", "--disable-userns"]
    command += ["--die-with-parent", "--new-session", "--dev", "/dev"]
    for system_directory in SYSTEM_DIRECTORIES:
        path = Path(system_directory)
        if path.is_symlink():
            command += ["--symlink", os.readlink(path), system_directory]
        elif path.is_dir():
            command += ["--ro-bind", system_directory, system_directory]
    for interpreter_directory in interpreter_directories():
        command += ["--ro-bind", str(interpreter_directory), str(interpreter_directory)]
    resolved_corpora = str(corpora_dir.resolve())
    command += ["--ro-bind", resolved_corpora, resolved_corpora]
    command += ["--bind", str(directory), str(directory)]
    command += ["--remount-ro", "/dev", "--remount-ro", "/"]
    return [*command, "--chdir", str(directory)]


def run_in_process(
    corpora_dir: Path,
    dataset_name: str,
    code: str,
    wrapper: Path | None = None,
    scratch_dir: Path | None = None,
) -> dict:
    """Run code in a new interpreter that shares nothing with this one."""
    with tempfile.TemporaryDirectory(dir=scratch_dir) as directory:
        report_path = Path(directory) / "report.json"
        environment = {
            "PYTHONPATH": os.pathsep.join(import_paths()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PATH": os.defpath,
            "HOME": directory,
            "TMPDIR": directory,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        runner_arguments = [
            "--corpora-dir",
            str(corpora_dir.resolve()),
            "--dataset",
            dataset_name,
            "--report",
            str(report_path),
        ]
        command = [interpreter_program(), "-s", "-m", "surgery_mcp.sandbox.runner", *runner_arguments]
        if wrapper is not None:
            command = [*isolation_command(wrapper, Path(directory), corpora_dir), *command]
        try:
            completed = subprocess.run(
                command,
                input=code,
                text=True,
                capture_output=True,
                timeout=RUN_TIMEOUT_SECONDS,
                cwd=directory,
                env=environment,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return failure(f"the code did not finish within {RUN_TIMEOUT_SECONDS} seconds")
        if not report_path.exists():
            if completed.returncode in STOPPED_BY_KERNEL_CODES:
                return failure(STOPPED_BY_KERNEL_MESSAGE)
            diagnostic = completed.stderr.strip()[-MAX_DIAGNOSTIC_CHARACTERS:]
            return failure(f"the process stopped with exit code {completed.returncode}. {diagnostic}".strip())
        return json.loads(report_path.read_text())


def make_run_python(
    corpora_dir: Path, wrapper: Path | None = None, scratch_dir: Path | None = None
) -> Callable[[str, str], Awaitable[dict]]:
    """Build the async function that runs model-written Python with bounded concurrency."""
    free_slots = asyncio.Semaphore(MAX_CONCURRENT_RUNS)

    async def run_python(dataset_name: str, code: str) -> dict:
        async with free_slots:
            return await asyncio.to_thread(run_in_process, corpora_dir, dataset_name, code, wrapper, scratch_dir)

    return run_python
