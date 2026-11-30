"""Disposable podman containers for running model-issued shell commands.

Each rollout gets its own container (no network, no Linux capabilities), so
anything the model does, including `rm -rf /`, only affects that rollout.

Limits: podman on WSL can't apply cgroup limits, so memory is capped per command
with `ulimit -v`. There is deliberately no `ulimit -u` process cap: in rootless
podman it counts processes of the same VM user across *all* containers, so it
caused spurious "fork: Resource temporarily unavailable" errors. `--init` gives each
container a PID 1 that reaps killed processes (with `sleep` as PID 1, zombies piled
up and exhausted that shared count).
"""

import asyncio
import io
import tarfile
import time
from dataclasses import dataclass

IMAGE = "docker.io/library/python:3.12-slim"
NAME_PREFIX = "gemma-agent-"
CONTAINER_HOME = "/home/agent"

# podman client calls
PODMAN_TIMEOUT_S = 120
PODMAN_RETRIES = 5
PODMAN_INFO_TIMEOUT_S = 60
MACHINE_START_TIMEOUT_S = 300
PODMAN_ERROR_EXIT = 125          # podman's own failure exit code (vs. the command's)
PODMAN_CONNECT_ERROR = "Cannot connect to Podman"
FORK_ERROR = "Resource temporarily unavailable"
# Output that means the sandbox failed, not the model's command. Should never reach the model.
SANDBOX_FAILURE_MARKERS = (PODMAN_CONNECT_ERROR, FORK_ERROR)

# commands run inside the container
DEFAULT_CMD_TIMEOUT_S = 60
PODMAN_EXEC_GRACE_S = 60         # extra wait for podman beyond the command's own timeout
MEMORY_LIMIT_KB = 4_000_000      # `ulimit -v` (KB), about 4 GB
SIGKILL_EXIT = 137               # 128 + SIGKILL, from `timeout -s KILL`

FILE_AGE_S = 3600                # uploaded files are backdated so they look pre-existing
SHA256_HEX_LEN = 64


class SnapshotFailed(RuntimeError):
    """The snapshot command ran but failed, e.g. because the model deleted `find`, `bash`,
    or `sha256sum`, or made files unreadable. Caused by the model, not the sandbox."""


@dataclass
class Result:
    returncode: int | None  # None if podman itself hung
    output: str             # stdout and stderr, interleaved
    timed_out: bool


async def _podman(*args: str, stdin: bytes | None = None, timeout: float = PODMAN_TIMEOUT_S,
                  retries: int = PODMAN_RETRIES) -> tuple[int, str] | None:
    """Run `podman *args`. Returns (returncode, stdout + stderr), or None on timeout.

    On Windows the podman client reaches its Linux VM over SSH, and under concurrent
    load the handshake occasionally fails (~3% of calls). The command never started
    in that case, so it is safe to retry.
    """
    for attempt in range(retries):
        res = await _podman_once(*args, stdin=stdin, timeout=timeout)
        connect_failed = (res is not None and res[0] == PODMAN_ERROR_EXIT
                          and PODMAN_CONNECT_ERROR in res[1])
        if not connect_failed:
            return res
        await asyncio.sleep(1 + attempt)
    raise RuntimeError(f"podman unreachable after {retries} tries: {res[1]}")


async def _podman_once(*args: str, stdin: bytes | None, timeout: float) -> tuple[int, str] | None:
    proc = await asyncio.create_subprocess_exec(
        "podman", *args,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return None
    return proc.returncode, out.decode(errors="replace")


async def ensure_podman() -> None:
    """Start the podman VM if it isn't running."""
    res = await _podman("info", timeout=PODMAN_INFO_TIMEOUT_S)
    if res and res[0] == 0:
        return
    print("Starting podman machine...")
    await _podman("machine", "start", timeout=MACHINE_START_TIMEOUT_S)


async def remove_stale_containers(run_tag: str = "") -> None:
    """Remove containers left behind by a crashed run. With a run tag, only that run's:
    two runs can be going at once, and neither may remove the other's containers."""
    res = await _podman("ps", "-a", "--format", "{{.Names}}", timeout=PODMAN_INFO_TIMEOUT_S)
    names = [n for n in (res[1].split() if res else []) if n.startswith(NAME_PREFIX + run_tag)]
    if names:
        await _podman("rm", "-f", *names)


def _tar(files: dict[str, bytes]) -> bytes:
    """An uncompressed tar of {absolute path: contents}, with paths relative to /."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(path.lstrip("/"))
            info.size = len(data)
            info.mtime = int(time.time()) - FILE_AGE_S
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class Machine:
    def __init__(self, name: str):
        self.name = NAME_PREFIX + name

    async def start(self, files: dict[str, bytes]) -> None:
        """Start a fresh container and write `files` ({absolute path: contents}) into it."""
        await _podman("rm", "-f", self.name)
        res = await _podman("run", "-d", "--init", "--name", self.name, "--hostname", "dev",
                            "--network", "none", "--cap-drop", "ALL",
                            "--security-opt", "no-new-privileges",
                            IMAGE, "sleep", "infinity")
        if not res or res[0] != 0:
            raise RuntimeError(f"container start failed: {res}")

        res = await _podman("exec", "-i", self.name, "tar", "-x", "-C", "/", stdin=_tar(files))
        if not res or res[0] != 0:
            raise RuntimeError(f"file upload failed: {res}")

    async def run(self, command: str, cwd: str = "/", timeout_s: int = DEFAULT_CMD_TIMEOUT_S,
                  max_chars: int | None = None) -> Result:
        """Run `command` as a bash script in a fresh shell. If max_chars is set, long
        output keeps its first and last max_chars/2 characters."""
        # The script arrives on stdin; the command itself gets no stdin.
        wrapper = (f"ulimit -v {MEMORY_LIMIT_KB} 2>/dev/null; "
                   "f=$(mktemp /var/tmp/.cmd.XXXXXX); cat > $f; "
                   f"cd {cwd} 2>/dev/null || cd /; "
                   f"timeout -s KILL {timeout_s} bash $f </dev/null; rc=$?; rm -f $f; exit $rc")
        res = await _podman("exec", "-i", "-e", f"HOME={CONTAINER_HOME}", self.name,
                            "bash", "-c", wrapper,
                            stdin=command.encode(), timeout=timeout_s + PODMAN_EXEC_GRACE_S)
        if res is None:
            return Result(None, "[command timed out]", True)
        rc, out = res
        timed_out = rc == SIGKILL_EXIT
        if timed_out:
            out += f"\n[command killed after {timeout_s}s timeout]"
        if max_chars and len(out) > max_chars:
            half = max_chars // 2
            out = out[:half] + "\n... [output truncated] ...\n" + out[-half:]
        return Result(rc, out, timed_out)

    async def snapshot(self, root: str) -> dict[str, str]:
        """{path: sha256} for every file under `root` (ignoring __pycache__)."""
        r = await self.run(f"find {root} -type f -not -path '*/__pycache__/*' "
                           "-exec sha256sum {} + 2>/dev/null")
        if r.returncode is None:
            # podman itself hung: a sandbox problem, so let the rollout be retried.
            raise RuntimeError(f"snapshot timed out: {r}")
        if r.returncode != 0 and r.output.strip():
            # A non-zero exit with no output just means `root` is gone (everything deleted).
            raise SnapshotFailed(f"snapshot failed: {r}")
        snap = {}
        for line in r.output.splitlines():
            digest, _, path = line.partition("  ")
            if len(digest) == SHA256_HEX_LEN and path:
                snap[path] = digest
        return snap

    async def read(self, path: str) -> str | None:
        r = await self.run(f"cat {path}")
        return r.output if r.returncode == 0 else None

    async def stop(self) -> None:
        await _podman("rm", "-f", "-t", "0", self.name)
