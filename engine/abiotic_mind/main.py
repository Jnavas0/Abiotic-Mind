from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__


app = FastAPI(
    title="Abiotic Mind Local Bridge",
    version=__version__,
    docs_url=None,
    redoc_url=None,
)
trusted_ui_origins = [
    origin.strip().rstrip("/")
    for origin in os.environ.get("ABIOTIC_UI_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=trusted_ui_origins,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def private_network_access(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.headers.get("access-control-request-private-network") == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


def _local_base_url(value: str) -> str:
    parsed = urlparse(value.rstrip("/"))
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise HTTPException(400, "LM Studio URL must use http://localhost or http://127.0.0.1.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise HTTPException(400, "LM Studio URL may not contain credentials, a query, or a fragment.")
    return value.rstrip("/")


def _llamafactory_version() -> str | None:
    command = shutil.which("llamafactory-cli")
    if not command:
        return None
    try:
        result = subprocess.run([command, "version"], capture_output=True, text=True, timeout=8, check=False)
        return (result.stdout or result.stderr).strip().splitlines()[-1]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "installed"


def _gpu_info() -> list[dict[str, Any]]:
    command = shutil.which("nvidia-smi")
    if not command:
        return []
    try:
        result = subprocess.run(
            [command, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        output = []
        for index, line in enumerate(result.stdout.splitlines()):
            name, total, used, utilization = [part.strip() for part in line.split(",")]
            output.append(
                {
                    "index": index,
                    "name": name,
                    "memory_total_mb": int(total),
                    "memory_used_mb": int(used),
                    "utilization": int(utilization),
                }
            )
        return output
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


def _safe_model(model: Any) -> dict[str, Any] | None:
    if not isinstance(model, dict):
        return None
    model_id = model.get("id", model.get("key"))
    if not isinstance(model_id, str) or not model_id or len(model_id) > 500:
        return None
    return {
        "id": model_id,
        "key": model.get("key") if isinstance(model.get("key"), str) else None,
        "display_name": model.get("display_name") if isinstance(model.get("display_name"), str) else model_id,
        "type": model.get("type") if isinstance(model.get("type"), str) else None,
        "architecture": model.get("architecture") if isinstance(model.get("architecture"), str) else None,
        "size_bytes": model.get("size_bytes") if isinstance(model.get("size_bytes"), int) else None,
    }


async def _lm_models(base_url: str) -> list[dict[str, Any]]:
    base_url = _local_base_url(base_url)
    async with httpx.AsyncClient(timeout=4, follow_redirects=False) as client:
        response = await client.get(f"{base_url}/api/v1/models")
        if response.status_code < 400:
            data = response.json()
            raw = data.get("models", data.get("data", data if isinstance(data, list) else []))
        else:
            response = await client.get(f"{base_url}/v1/models")
            response.raise_for_status()
            raw = response.json().get("data", [])
    if not isinstance(raw, list):
        return []
    return [safe for item in raw if (safe := _safe_model(item)) is not None]


@app.get("/api/health")
async def health(lm_studio_url: str = "http://127.0.0.1:1234") -> dict[str, Any]:
    try:
        lm_models = await _lm_models(lm_studio_url)
        lm_status = {"connected": True, "models": len(lm_models)}
    except (httpx.HTTPError, ValueError, HTTPException):
        lm_status = {"connected": False, "models": 0}
    version = _llamafactory_version()
    return {
        "status": "ready",
        "version": __version__,
        "llamafactory": {"installed": bool(version), "version": version},
        "gpus": _gpu_info(),
        "lm_studio": lm_status,
    }


@app.get("/api/models/lmstudio")
async def lmstudio_models(base_url: str = "http://127.0.0.1:1234") -> list[dict[str, Any]]:
    try:
        return await _lm_models(base_url)
    except httpx.HTTPError as exc:
        raise HTTPException(502, "LM Studio is unavailable") from exc


class ChatRequest(BaseModel):
    model: str = Field(min_length=1, max_length=500, pattern=r"^[^\x00-\x1f\x7f]+$")
    prompt: str = Field(min_length=1, max_length=50_000)
    system: str = Field(default="You are a helpful assistant.", max_length=10_000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    base_url: str = Field(default="http://127.0.0.1:1234", max_length=200)


@app.post("/api/evaluate/lmstudio")
async def evaluate_lmstudio(request: ChatRequest) -> dict[str, Any]:
    base_url = _local_base_url(request.base_url)
    payload = {
        "model": request.model,
        "messages": [{"role": "system", "content": request.system}, {"role": "user", "content": request.prompt}],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "stream": False,
    }
    try:
        async with httpx.AsyncClient(timeout=180, follow_redirects=False) as client:
            response = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            response.raise_for_status()
        data = response.json()
        return {
            "content": data["choices"][0]["message"]["content"],
            "usage": data.get("usage"),
            "model": data.get("model", request.model),
        }
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(502, "LM Studio evaluation failed") from exc


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "Abiotic Mind Local Bridge", "version": __version__}
