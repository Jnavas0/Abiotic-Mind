from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from .settings import Settings


class CloudProviderError(RuntimeError):
    def __init__(self, message: str, *, uncertain: bool = False):
        super().__init__(message)
        self.uncertain = uncertain


@dataclass(frozen=True, slots=True)
class CloudResource:
    id: str
    cost_per_hour: float | None
    raw_status: str | None = None


class RunPodProvider:
    """Small adapter around RunPod's versioned REST Pod API."""

    name = "runpod"

    def __init__(self, settings: Settings):
        if not settings.runpod_api_key:
            raise CloudProviderError("RUNPOD_API_KEY is not configured")
        if not settings.runpod_image:
            raise CloudProviderError("RUNPOD_IMAGE is not configured")
        self.settings = settings
        self.headers = {
            "Authorization": f"Bearer {settings.runpod_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def create_runner(self, *, job_id: str, agent_token: str) -> CloudResource:
        payload: dict[str, Any] = {
            "name": f"abiotic-{job_id}",
            "computeType": "GPU",
            "cloudType": self.settings.runpod_cloud_type,
            "gpuCount": 1,
            "gpuTypeIds": [item.strip() for item in self.settings.runpod_gpu_type_ids.split(",") if item.strip()],
            "gpuTypePriority": "availability",
            "allowedCudaVersions": ["12.8", "12.6", "12.4", "12.1"],
            "imageName": self.settings.runpod_image,
            "containerDiskInGb": 100,
            "volumeInGb": 100,
            "volumeMountPath": "/workspace",
            "interruptible": False,
            "locked": False,
            "globalNetworking": False,
            "supportPublicIp": False,
            "env": {
                "ABIOTIC_CONTROL_PLANE_URL": self.settings.public_url.rstrip("/"),
                "ABIOTIC_AGENT_TOKEN": agent_token,
                "ABIOTIC_TARGET_JOB_ID": job_id,
                "ABIOTIC_AGENT_KIND": "cloud",
                "ABIOTIC_AGENT_ONCE": "true",
            },
        }
        try:
            response = httpx.post(
                f"{self.settings.runpod_api_url.rstrip('/')}/pods",
                headers=self.headers,
                json=payload,
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError):
                detail = exc.response.text[:500]
            uncertain = not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code in {408, 409} or exc.response.status_code >= 500
            raise CloudProviderError(
                f"RunPod could not create the GPU runner. {detail}".strip(),
                uncertain=uncertain,
            ) from exc
        resource_id = data.get("id")
        if not resource_id:
            raise CloudProviderError("RunPod returned no Pod ID", uncertain=True)
        raw_cost = data.get("adjustedCostPerHr", data.get("costPerHr"))
        try:
            cost = float(raw_cost) if raw_cost is not None else None
        except (TypeError, ValueError):
            cost = None
        return CloudResource(id=str(resource_id), cost_per_hour=cost, raw_status=data.get("desiredStatus"))

    def find_runner(self, *, job_id: str) -> CloudResource | None:
        """Find a Pod created for a job after an interrupted dispatch.

        Pod creation is not an atomic operation with our database commit. The
        deterministic name lets the dispatcher recover the provider resource
        instead of creating a duplicate GPU after a process restart.
        """

        name = f"abiotic-{job_id}"
        try:
            response = httpx.get(
                f"{self.settings.runpod_api_url.rstrip('/')}/pods",
                headers=self.headers,
                params={"name": name},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise CloudProviderError("RunPod runners could not be reconciled") from exc

        if isinstance(data, list):
            pods = data
        elif isinstance(data, dict):
            candidate = data.get("items", data.get("pods", data.get("data", [])))
            pods = candidate if isinstance(candidate, list) else []
        else:
            pods = []

        for pod in pods:
            if not isinstance(pod, dict) or pod.get("name") != name or not pod.get("id"):
                continue
            raw_status = str(pod.get("desiredStatus", "")).upper()
            if raw_status in {"EXITED", "TERMINATED"}:
                continue
            raw_cost = pod.get("adjustedCostPerHr", pod.get("costPerHr"))
            try:
                cost = float(raw_cost) if raw_cost is not None else None
            except (TypeError, ValueError):
                cost = None
            return CloudResource(
                id=str(pod["id"]),
                cost_per_hour=cost,
                raw_status=raw_status or None,
            )
        return None

    def delete_runner(self, resource_id: str) -> None:
        try:
            response = httpx.delete(
                f"{self.settings.runpod_api_url.rstrip('/')}/pods/{resource_id}",
                headers=self.headers,
                timeout=30,
            )
            if response.status_code not in {200, 202, 204, 404}:
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise CloudProviderError(f"RunPod runner {resource_id} could not be released") from exc


def cloud_provider(settings: Settings) -> RunPodProvider:
    if settings.cloud_provider == "runpod":
        return RunPodProvider(settings)
    raise CloudProviderError("Cloud training is not enabled")
