from __future__ import annotations

import argparse
import json
from typing import Any

from sqlalchemy import select

from .db import AuditEvent, Database, Organization
from .settings import get_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Abiotic Mind operator administration")
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser("show-entitlement", help="Show one workspace's current limits")
    show.add_argument("--organization", required=True, help="Organization slug")

    update = commands.add_parser("set-entitlement", help="Update a workspace plan and quotas")
    update.add_argument("--organization", required=True, help="Organization slug")
    update.add_argument("--gpu-seconds", type=int, help="Monthly managed GPU seconds")
    update.add_argument("--storage-bytes", type=int, help="Maximum retained dataset and artifact bytes")
    update.add_argument("--plan", choices=["trial", "professional", "business", "enterprise"])
    return parser


def _payload(organization: Organization) -> dict[str, Any]:
    return {
        "organization_id": organization.id,
        "slug": organization.slug,
        "plan": organization.plan,
        "gpu_seconds_limit": organization.gpu_seconds_limit,
        "storage_bytes_limit": organization.storage_bytes_limit,
        "suspended": organization.suspended,
    }


def main() -> None:
    args = _parser().parse_args()
    if getattr(args, "gpu_seconds", None) is not None and args.gpu_seconds < 0:
        raise SystemExit("--gpu-seconds must be zero or greater")
    if getattr(args, "storage_bytes", None) is not None and args.storage_bytes < 1024:
        raise SystemExit("--storage-bytes must be at least 1024")

    settings = get_settings()
    database = Database(settings)
    with database.session_factory() as session:
        query = select(Organization).where(Organization.slug == args.organization)
        if args.command == "set-entitlement" and session.bind and session.bind.dialect.name == "postgresql":
            query = query.with_for_update()
        organization = session.scalar(query)
        if not organization:
            raise SystemExit(f"organization not found: {args.organization}")

        if args.command == "set-entitlement":
            changes: dict[str, dict[str, Any]] = {}
            for field, value in (
                ("gpu_seconds_limit", args.gpu_seconds),
                ("storage_bytes_limit", args.storage_bytes),
                ("plan", args.plan),
            ):
                if value is None or getattr(organization, field) == value:
                    continue
                changes[field] = {"from": getattr(organization, field), "to": value}
                setattr(organization, field, value)
            if not changes:
                raise SystemExit("provide at least one changed entitlement value")
            session.add(
                AuditEvent(
                    organization_id=organization.id,
                    action="organization.entitlement_updated",
                    resource_type="organization",
                    resource_id=organization.id,
                    detail_json={"source": "operator_cli", "changes": changes},
                )
            )
            session.commit()
        print(json.dumps(_payload(organization), sort_keys=True))


if __name__ == "__main__":
    main()
