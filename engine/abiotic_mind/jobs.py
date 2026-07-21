from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import TrainingConfig, write_training_yaml


@dataclass(slots=True)
class Job:
    id: str
    name: str
    status: str
    created_at: str
    config_path: str
    output_dir: str
    log_path: str
    pid: int | None = None
    return_code: int | None = None


class JobManager:
    def __init__(self, home: Path):
        self.home = home
        self.dataset_dir = home / "datasets"
        self.config_dir = home / "configs"
        self.output_root = home / "outputs"
        self.log_dir = home / "logs"
        self.state_dir = home / "jobs"
        for path in (self.dataset_dir, self.config_dir, self.output_root, self.log_dir, self.state_dir):
            path.mkdir(parents=True, exist_ok=True)
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._lock = threading.Lock()

    def _state_path(self, job_id: str) -> Path:
        return self.state_dir / f"{job_id}.json"

    def _save(self, job: Job) -> None:
        self._state_path(job.id).write_text(json.dumps(asdict(job), indent=2), encoding="utf-8")

    def _load(self, job_id: str) -> Job:
        path = self._state_path(job_id)
        if not path.exists():
            raise KeyError(job_id)
        return Job(**json.loads(path.read_text(encoding="utf-8")))

    def _refresh(self, job: Job) -> Job:
        process = self._processes.get(job.id)
        if process is not None:
            return_code = process.poll()
            if return_code is not None and job.status in {"running", "paused"}:
                job.return_code = return_code
                job.status = "completed" if return_code == 0 else "failed"
                self._save(job)
                self._processes.pop(job.id, None)
        return job

    def list(self) -> list[dict[str, Any]]:
        jobs = [self._refresh(self._load(path.stem)) for path in self.state_dir.glob("*.json")]
        jobs.sort(key=lambda item: item.created_at, reverse=True)
        return [self.public(job) for job in jobs]

    def get(self, job_id: str) -> dict[str, Any]:
        return self.public(self._refresh(self._load(job_id)))

    def public(self, job: Job) -> dict[str, Any]:
        payload = asdict(job)
        payload["tail"] = self.tail(job.id, 40)
        trainer_state = Path(job.output_dir) / "trainer_log.jsonl"
        if trainer_state.exists():
            try:
                lines = [line for line in trainer_state.read_text(encoding="utf-8").splitlines() if line.strip()]
                if lines:
                    payload["metrics"] = json.loads(lines[-1])
            except (OSError, json.JSONDecodeError):
                pass
        return payload

    def start(self, config: TrainingConfig) -> dict[str, Any]:
        command = shutil.which("llamafactory-cli")
        if not command:
            raise RuntimeError("llamafactory-cli is not installed or not on PATH.")
        job_id = uuid.uuid4().hex[:12]
        output_dir = self.output_root / f"{config.output_name}-{job_id}"
        config_path = self.config_dir / f"{job_id}.yaml"
        log_path = self.log_dir / f"{job_id}.log"
        write_training_yaml(config, dataset_dir=self.dataset_dir, output_dir=output_dir, path=config_path)
        log_handle = log_path.open("a", encoding="utf-8", buffering=1)
        process = subprocess.Popen(
            [command, "train", str(config_path)],
            cwd=str(self.home),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        job = Job(
            id=job_id,
            name=config.output_name,
            status="running",
            created_at=datetime.now(UTC).isoformat(),
            config_path=str(config_path),
            output_dir=str(output_dir),
            log_path=str(log_path),
            pid=process.pid,
        )
        with self._lock:
            self._processes[job_id] = process
            self._save(job)
        return self.public(job)

    def action(self, job_id: str, action: str) -> dict[str, Any]:
        job = self._refresh(self._load(job_id))
        process = self._processes.get(job_id)
        if not process or process.poll() is not None:
            raise RuntimeError("This job is not controlled by the current engine process.")
        if action == "cancel":
            process.terminate()
            job.status = "cancelled"
        elif action == "pause":
            if os.name == "nt":
                raise RuntimeError("Pause is unavailable on Windows; cancel the run or lower GPU use instead.")
            os.kill(process.pid, signal.SIGSTOP)
            job.status = "paused"
        elif action == "resume":
            if os.name == "nt":
                raise RuntimeError("Resume is unavailable on Windows.")
            os.kill(process.pid, signal.SIGCONT)
            job.status = "running"
        else:
            raise ValueError("Unknown action.")
        self._save(job)
        return self.public(job)

    def tail(self, job_id: str, lines: int = 80) -> list[str]:
        try:
            job = self._load(job_id)
        except KeyError:
            return []
        path = Path(job.log_path)
        if not path.exists():
            return []
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-max(1, min(lines, 500)) :]

