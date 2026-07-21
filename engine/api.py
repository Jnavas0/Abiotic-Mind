from __future__ import annotations

import os

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "abiotic_mind.control_plane:create_app",
        factory=True,
        host=os.environ.get("ABIOTIC_API_HOST", "0.0.0.0"),
        port=int(os.environ.get("ABIOTIC_API_PORT", "7331")),
        proxy_headers=True,
        forwarded_allow_ips=os.environ.get("ABIOTIC_FORWARDED_ALLOW_IPS", "127.0.0.1"),
        access_log=os.environ.get("ABIOTIC_ACCESS_LOG", "true").lower() == "true",
    )

