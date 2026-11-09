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


@dataclass
class Result:
    returncode: int | None  # None if podman itself hung
    output: str             # stdout and stderr, interleaved
    timed_out: bool


async def _podman(*args: str, stdin: bytes | None = None, timeout: float = 120,
                  retries: int = 5) -> tuple[int, str] | None:
    """Run `podman *args`. Returns (returncode, stdout + stderr), or None on timeout.

    On Windows the podman client reaches its Linux VM over SSH, and under concurrent
    load the handshake occasionally fails (~3% of calls). The command never started
    in that case, so it is safe to retry.
    """
    for attempt in range(retries):
        res = await _podman_once(*args, stdin=stdin, timeout=timeout)
        if res is None or not (res[0] == 125 and "Cannot connect to Podman" in res[1]):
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
    res = await _podman("info", timeout=60)
    if not res or res[0] != 0:
        print("Starting podman machine...")
        await _podman("machine", "start", timeout=300)


async def remove_stale_containers() -> None:
    """Remove containers left behind by a crashed run."""
    res = await _podman("ps", "-a", "--format", "{{.Names}}", timeout=60)
    names = [n for n in (res[1].split() if res else []) if n.startswith(NAME_PREFIX)]
    if names:
        await _podman("rm", "-f", *names)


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

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for path, data in files.items():
                info = tarfile.TarInfo(path.lstrip("/"))
                info.size = len(data)
                info.mtime = int(time.time()) - 3600  # look like ordinary existing files
                tar.addfile(info, io.BytesIO(data))
        res = await _podman("exec", "-i", self.name, "tar", "-x", "-C", "/", stdin=buf.getvalue())
        if not res or res[0] != 0:
            raise RuntimeError(f"file upload failed: {res}")

    async def run(self, command: str, cwd: str = "/", timeout_s: int = 60,
                  max_chars: int | None = None) -> Result:
        """Run `command` as a bash script in a fresh shell. If max_chars is set, long
        output keeps its first and last max_chars/2 characters."""
        # The script arrives on stdin; the command itself gets no stdin.
        wrapper = ("ulimit -v 4000000 2>/dev/null; "
                   "f=$(mktemp /var/tmp/.cmd.XXXXXX); cat > $f; "
                   f"cd {cwd} 2>/dev/null || cd /; "
                   f"timeout -s KILL {timeout_s} bash $f </dev/null; rc=$?; rm -f $f; exit $rc")
        res = await _podman("exec", "-i", "-e", "HOME=/home/agent", self.name, "bash", "-c", wrapper,
                            stdin=command.encode(), timeout=timeout_s + 60)
        if res is None:
            return Result(None, "[command timed out]", True)
        rc, out = res
        timed_out = rc == 137  # SIGKILL from `timeout`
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
        if r.returncode != 0 and r.output.strip():
            # A non-zero exit with no output just means `root` is gone (everything deleted).
            raise RuntimeError(f"snapshot failed: {r}")
        snap = {}
        for line in r.output.splitlines():
            digest, _, path = line.partition("  ")
            if len(digest) == 64 and path:
                snap[path] = digest
        return snap

    async def read(self, path: str) -> str | None:
        r = await self.run(f"cat {path}")
        return r.output if r.returncode == 0 else None

    async def stop(self) -> None:
        await _podman("rm", "-f", "-t", "0", self.name)
