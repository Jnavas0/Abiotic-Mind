from __future__ import annotations

import hashlib
import json
import os
import queue
import random
import re
import shutil
import subprocess
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import psutil
import yaml

from . import __version__
from .config import TrainingConfig, write_training_yaml
from .datasets import dataset_definition


class AgentError(RuntimeError):
    pass


@dataclass(slots=True)
class AgentSettings:
    control_plane_url: str
    token: str
    home: Path
    poll_seconds: int = 5
    once: bool = False
    retain_workspaces: bool = True

    @classmethod
    def from_environment(cls) -> "AgentSettings":
        url = os.environ.get("ABIOTIC_CONTROL_PLANE_URL", "").rstrip("/")
        token = os.environ.get("ABIOTIC_AGENT_TOKEN", "")
        parsed = urlsplit(url)
        is_https = parsed.scheme == "https" and bool(parsed.hostname)
        is_loopback_http = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if (
            not url
            or not (is_https or is_loopback_http)
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise AgentError("Set ABIOTIC_CONTROL_PLANE_URL to HTTPS (or localhost for development)")
        if not token.startswith("am_agent_"):
            raise AgentError("Set the one-time ABIOTIC_AGENT_TOKEN from the Runners screen")
        home = Path(os.environ.get("ABIOTIC_AGENT_HOME", Path.home() / ".abiotic-mind-agent")).expanduser().resolve()
        kind = os.environ.get("ABIOTIC_AGENT_KIND", "local")
        return cls(
            control_plane_url=url,
            token=token,
            home=home,
            poll_seconds=max(1, int(os.environ.get("ABIOTIC_AGENT_POLL_SECONDS", "5"))),
            once=os.environ.get("ABIOTIC_AGENT_ONCE", "false").lower() in {"1", "true", "yes"},
            retain_workspaces=os.environ.get("ABIOTIC_RETAIN_WORKSPACES", "true" if kind == "local" else "false").lower()
            in {"1", "true", "yes"},
        )


def _gpu_info() -> list[dict[str, Any]]:
    command = shutil.which("nvidia-smi")
    if not command:
        return []
    try:
        result = subprocess.run(
            [command, "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        output = []
        for line in result.stdout.splitlines():
            index, name, memory, capability = [part.strip() for part in line.split(",", 3)]
            output.append(
                {
                    "index": int(index),
                    "name": name,
                    "memory_total_mb": int(memory),
                    "compute_capability": capability,
                }
            )
        return output
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


def _llamafactory_version() -> str | None:
    command = shutil.which("llamafactory-cli")
    if not command:
        return None
    try:
        result = subprocess.run([command, "version"], capture_output=True, text=True, timeout=10, check=False)
        return (result.stdout or result.stderr).strip().splitlines()[-1]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "installed"


def _capabilities(home: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(home)
    return {
        "gpus": _gpu_info(),
        "llamafactory": _llamafactory_version(),
        "disk_free_bytes": usage.free,
        "platform": os.name,
    }


def _process_tree(process: subprocess.Popen[str]) -> list[psutil.Process]:
    try:
        root = psutil.Process(process.pid)
        return list(reversed(root.children(recursive=True))) + [root]
    except psutil.Error:
        return []


def _suspend(process: subprocess.Popen[str]) -> None:
    for child in _process_tree(process):
        try:
            child.suspend()
        except psutil.Error:
            pass


def _resume(process: subprocess.Popen[str]) -> None:
    for child in reversed(_process_tree(process)):
        try:
            child.resume()
        except psutil.Error:
            pass


def _terminate(process: subprocess.Popen[str]) -> None:
    processes = _process_tree(process)
    for child in processes:
        try:
            child.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(processes, timeout=20)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=5)


def _training_environment(home: Path, huggingface_token: str | None) -> dict[str, str]:
    allowed_names = {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "TMPDIR",
        "TZ",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
    allowed_prefixes = ("CUDA_", "NCCL_", "TORCH_")
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in allowed_names or key.startswith(allowed_prefixes)
    }
    environment.update(
        PYTHONUNBUFFERED="1",
        HF_HOME=str(home / "cache" / "huggingface"),
        TRANSFORMERS_CACHE=str(home / "cache" / "huggingface" / "transformers"),
        TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true",
    )
    if huggingface_token:
        environment["HF_TOKEN"] = huggingface_token
    return environment


class AbioticAgent:
    def __init__(self, settings: AgentSettings):
        self.settings = settings
        self.settings.home.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(
            base_url=settings.control_plane_url,
            headers={"Authorization": f"Bearer {settings.token}", "User-Agent": f"abiotic-agent/{__version__}"},
            timeout=httpx.Timeout(60, read=180),
            follow_redirects=False,
        )

    def heartbeat(self) -> None:
        response = self.client.post(
            "/v1/agent/heartbeat",
            json={"version": __version__, "capabilities": _capabilities(self.settings.home)},
        )
        response.raise_for_status()

    def lease(self) -> dict[str, Any] | None:
        response = self.client.post("/v1/agent/lease")
        if response.status_code == 204:
            return None
        response.raise_for_status()
        return response.json()

    def _lease_headers(self, lease: dict[str, Any]) -> dict[str, str]:
        return {"X-Abiotic-Lease": str(lease["lease_token"])}

    def event(
        self,
        lease: dict[str, Any],
        *,
        message: str = "",
        event_type: str = "log",
        level: str = "info",
        metrics: dict[str, Any] | None = None,
        progress: float | None = None,
    ) -> str:
        response = self.client.post(
            f"/v1/agent/jobs/{lease['job_id']}/events",
            headers=self._lease_headers(lease),
            json={
                "event_type": event_type,
                "level": level,
                "message": message[-16_000:],
                "metrics": metrics or {},
                "progress": progress,
            },
        )
        response.raise_for_status()
        return str(response.json().get("desired_state", "running"))

    def _download_dataset(self, lease: dict[str, Any], target: Path) -> None:
        dataset = lease["dataset"]
        headers = self._lease_headers(lease) if dataset.get("requires_agent_auth") else {}
        digest = hashlib.sha256()
        total = 0
        with self.client.stream("GET", dataset["url"], headers=headers) as response:
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_bytes(8 * 1024 * 1024):
                    total += len(chunk)
                    if total > int(dataset["size_bytes"]):
                        raise AgentError("Dataset download exceeded its declared size")
                    digest.update(chunk)
                    handle.write(chunk)
        if total != int(dataset["size_bytes"]) or digest.hexdigest() != dataset["sha256"]:
            target.unlink(missing_ok=True)
            raise AgentError("Dataset integrity check failed")

    def _upload_artifact(self, lease: dict[str, Any], archive: Path) -> tuple[int, str]:
        size = archive.stat().st_size
        digest = hashlib.sha256()
        with archive.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        sha256 = digest.hexdigest()
        artifact = lease["artifact"]
        if artifact.get("requires_agent_auth"):
            with archive.open("rb") as handle:
                response = self.client.put(
                    f"/v1/agent/jobs/{lease['job_id']}/artifact",
                    headers=self._lease_headers(lease),
                    files={"file": (archive.name, handle, "application/gzip")},
                    timeout=None,
                )
        else:
            with archive.open("rb") as handle:
                response = httpx.put(
                    artifact["url"],
                    content=handle,
                    headers={"Content-Type": "application/gzip", "x-amz-server-side-encryption": "AES256"},
                    timeout=None,
                )
        response.raise_for_status()
        return size, sha256

    def finish(
        self,
        lease: dict[str, Any],
        *,
        status: str,
        error: str | None = None,
        size: int | None = None,
        sha256: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        response = self.client.post(
            f"/v1/agent/jobs/{lease['job_id']}/finish",
            headers=self._lease_headers(lease),
            json={
                "status": status,
                "error": error,
                "artifact_size_bytes": size,
                "artifact_sha256": sha256,
                "metrics": metrics or {},
            },
        )
        response.raise_for_status()

    @staticmethod
    def _reader(stream: Any, lines: queue.Queue[str]) -> None:
        try:
            for line in iter(lambda: stream.readline(16_384), ""):
                value = line.rstrip()
                try:
                    lines.put_nowait(value)
                except queue.Full:
                    try:
                        lines.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        lines.put_nowait(value)
                    except queue.Full:
                        pass
        finally:
            stream.close()

    @staticmethod
    def _latest_metrics(output_dir: Path) -> dict[str, Any]:
        candidates = [output_dir / "trainer_log.jsonl", output_dir / "trainer_state.json"]
        for path in candidates:
            if not path.exists():
                continue
            try:
                if path.suffix == ".jsonl":
                    with path.open("rb") as handle:
                        size = handle.seek(0, os.SEEK_END)
                        handle.seek(max(0, size - 1_048_576))
                        tail = handle.read(1_048_576)
                    for raw in reversed(tail.splitlines()):
                        if not raw.strip():
                            continue
                        try:
                            value = json.loads(raw.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        return value if isinstance(value, dict) else {}
                    continue
                if path.stat().st_size > 16 * 1024 * 1024:
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                history = data.get("log_history", [])
                return history[-1] if history else data
            except (OSError, json.JSONDecodeError, TypeError, AttributeError):
                continue
        return {}

    def _monitor_training(
        self,
        lease: dict[str, Any],
        process: subprocess.Popen[str],
        output_dir: Path,
        config: TrainingConfig,
    ) -> tuple[bool, dict[str, Any]]:
        assert process.stdout is not None
        lines: queue.Queue[str] = queue.Queue(maxsize=512)
        reader = threading.Thread(target=self._reader, args=(process.stdout, lines), daemon=True)
        reader.start()
        started = time.monotonic()
        last_report = 0.0
        paused = False
        desired = "running"
        collected: list[str] = []
        max_runtime = int(lease.get("max_runtime_seconds") or 14_400)
        try:
            self.event(lease, event_type="status", message="LLaMA-Factory training process started")
            while process.poll() is None:
                while len(collected) < 120:
                    try:
                        collected.append(lines.get_nowait())
                    except queue.Empty:
                        break
                now = time.monotonic()
                if now - started > max_runtime:
                    raise AgentError(f"Training exceeded its {max_runtime}-second runtime limit")
                if now - last_report >= 5:
                    metrics = self._latest_metrics(output_dir)
                    progress = None
                    if metrics.get("epoch") is not None and config.num_train_epochs:
                        progress = min(0.99, float(metrics["epoch"]) / config.num_train_epochs)
                    desired = self.event(
                        lease,
                        message="\n".join(collected[-120:]),
                        metrics=metrics,
                        progress=progress,
                    )
                    collected.clear()
                    last_report = now
                if desired == "cancelled":
                    _terminate(process)
                    self.finish(lease, status="cancelled", error="Cancelled by user")
                    return False, {}
                if desired == "paused" and not paused:
                    _suspend(process)
                    paused = True
                    self.event(lease, event_type="status", message="Training process paused")
                elif desired == "running" and paused:
                    _resume(process)
                    paused = False
                    self.event(lease, event_type="status", message="Training process resumed")
                time.sleep(0.5)

            reader.join(timeout=2)
            while not lines.empty():
                collected.append(lines.get_nowait())
            if collected:
                self.event(lease, message="\n".join(collected[-120:]))
            metrics = self._latest_metrics(output_dir)
            if process.returncode != 0:
                tail = "\n".join(collected[-40:])[-8000:]
                self.finish(
                    lease,
                    status="failed",
                    error=f"LLaMA-Factory exited with code {process.returncode}.\n{tail}",
                    metrics=metrics,
                )
                return False, metrics
            return True, metrics
        finally:
            if process.poll() is None:
                _terminate(process)
            reader.join(timeout=2)

    @staticmethod
    def _package_artifact(output_dir: Path, archive: Path, *, max_bytes: int) -> None:
        uncompressed = 0
        for item in output_dir.rglob("*"):
            if item.is_symlink():
                raise AgentError("Training output contains a symbolic link and cannot be published")
            if item.is_file():
                uncompressed += item.stat().st_size
                if uncompressed > max_bytes:
                    raise AgentError("Training artifact exceeds the workspace storage allowance")
            elif not item.is_dir():
                raise AgentError("Training output contains an unsupported filesystem entry")
        with tarfile.open(archive, "w:gz") as handle:
            handle.add(output_dir, arcname="adapter", recursive=True)
        if archive.stat().st_size > max_bytes:
            archive.unlink(missing_ok=True)
            raise AgentError("Compressed training artifact exceeds the workspace storage allowance")

    def run_job(self, lease: dict[str, Any]) -> None:
        command = shutil.which("llamafactory-cli")
        if not command:
            raise AgentError("llamafactory-cli is not installed on this runner")
        job_id = str(lease["job_id"])
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise AgentError("The control plane returned an invalid job identifier")
        job_root = self.settings.home / "jobs" / job_id
        if job_root.is_symlink():
            raise AgentError("The job workspace cannot be a symbolic link")
        if job_root.exists():
            shutil.rmtree(job_root)
        dataset_dir = job_root / "data"
        output_dir = job_root / "output"
        config_path = job_root / "train.yaml"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        file_name = str(lease["dataset"]["file_name"])
        if Path(file_name).name != file_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", file_name):
            raise AgentError("The control plane returned an invalid dataset filename")
        dataset_path = dataset_dir / file_name
        self.event(lease, event_type="status", message="Downloading and verifying dataset")
        self._download_dataset(lease, dataset_path)
        dataset_info = {
            lease["dataset"]["name"]: dataset_definition(dataset_path.name, lease["dataset"]["format"])
        }
        (dataset_dir / "dataset_info.json").write_text(
            json.dumps(dataset_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        config = TrainingConfig(**lease["training_config"])
        write_training_yaml(config, dataset_dir=dataset_dir, output_dir=output_dir, path=config_path)

        environment = _training_environment(
            self.settings.home,
            str(lease["huggingface_token"]) if lease.get("huggingface_token") else None,
        )
        process = subprocess.Popen(
            [command, "train", str(config_path)],
            cwd=job_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment,
        )
        completed, metrics = self._monitor_training(lease, process, output_dir, config)
        if not completed:
            return
        archive = job_root / "adapter.tar.gz"
        self.event(lease, event_type="status", message="Packaging trained artifact")
        self._package_artifact(
            output_dir,
            archive,
            max_bytes=int(lease.get("max_artifact_bytes", 2 * 1024 * 1024 * 1024)),
        )
        size, sha256 = self._upload_artifact(lease, archive)
        self.finish(lease, status="succeeded", size=size, sha256=sha256, metrics=metrics)
        if not self.settings.retain_workspaces:
            shutil.rmtree(job_root, ignore_errors=True)

    def run(self) -> None:
        next_heartbeat = 0.0
        backoff = 1.0
        while True:
            try:
                now = time.monotonic()
                if now >= next_heartbeat:
                    self.heartbeat()
                    next_heartbeat = now + 30
                lease = self.lease()
                backoff = 1.0
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {401, 403}:
                    raise AgentError("The control plane rejected this runner credential") from exc
                time.sleep(backoff + random.uniform(0, min(1.0, backoff / 10)))
                backoff = min(60.0, backoff * 2)
                continue
            except httpx.HTTPError:
                time.sleep(backoff + random.uniform(0, min(1.0, backoff / 10)))
                backoff = min(60.0, backoff * 2)
                continue
            if lease:
                try:
                    self.run_job(lease)
                except Exception as exc:
                    try:
                        self.finish(lease, status="failed", error=str(exc)[:8000])
                    except Exception:
                        pass
                if self.settings.once:
                    return
                next_heartbeat = 0.0
            time.sleep(self.settings.poll_seconds)


def run() -> None:
    AbioticAgent(AgentSettings.from_environment()).run()


if __name__ == "__main__":
    run()
