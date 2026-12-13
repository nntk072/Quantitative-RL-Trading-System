"""Generate machine-readable CycloneDX SBOMs from authoritative lock and environment state."""

from __future__ import annotations

import json
import site
import tomllib
from importlib.metadata import distributions
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from tools.quality.local_checks.run_evidence import (
    ROOT,
    quality_file_sha256,
    quality_timestamp,
    write_quality_json,
)


def _normalize_pkg_name(name: str) -> str:
    """Normalize PEP 503 package names for lock/environment reconciliation."""
    return name.lower().replace("_", "-").replace(".", "-")


def _registry_host(registry: str) -> str | None:
    """Return the parsed registry hostname without trusting URL substrings."""
    value = registry.strip()
    if not value:
        return None
    parsed = urlsplit(value if "://" in value else f"//{value}")
    return (parsed.hostname or "").lower().rstrip(".") or None


def _is_non_pypi_wheel(name: str, version: str, source: dict[str, Any]) -> bool:
    """Identify accelerator or non-PyPI packages that need distinct provenance."""
    registry = str(source.get("registry", ""))
    registry_host = _registry_host(registry)
    return (name == "torch" and "+" in version) or (bool(registry) and registry_host != "pypi.org")


def generate_cyclonedx_sbom(
    out: Path,
    lock_path: Path | None = None,
    site_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Build a CycloneDX 1.5 JSON SBOM reconciling uv.lock and installed distributions.

    Args:
        out: Directory that receives ``sbom.cdx.json``.
        lock_path: Lockfile to reconcile. ``None`` uses ``uv.lock`` at the repository root.
        site_paths: Site-packages directories scanned for installed distributions. ``None`` uses
            ``site.getsitepackages()``.

    Returns:
        Status dict. It is ``missing_resource`` when the lockfile is absent. Otherwise it reports
        ``scope_limited`` or ``ok``, the SBOM path and hash, the lockfile hash, package counts, and
        the packages that could not be represented.
    """
    lock = lock_path or (ROOT / "uv.lock")
    if not lock.is_file():
        return {"status": "missing_resource", "reason": f"Missing lockfile: {lock}"}
    lock_sha = quality_file_sha256(lock)
    lock_data = tomllib.loads(lock.read_text(encoding="utf-8"))
    locked_packages = lock_data.get("package", [])

    paths = site_paths if site_paths is not None else site.getsitepackages()
    installed: dict[str, dict[str, Any]] = {}
    for dist in distributions(path=paths):
        raw_name = dist.metadata.get("Name") or ""
        if not raw_name:
            continue
        norm = _normalize_pkg_name(raw_name)
        direct_url = dist.read_text("direct_url.json")
        editable = False
        if direct_url:
            try:
                editable = bool(json.loads(direct_url).get("dir_info", {}).get("editable"))
            except (ValueError, TypeError):
                editable = False
        installed[norm] = {"name": raw_name, "version": dist.version, "editable": editable}

    components: list[dict[str, Any]] = []
    dependencies: list[dict[str, Any]] = []
    locked_names: set[str] = set()
    non_pypi_packages: list[dict[str, str]] = []
    not_installed_from_lock: list[dict[str, str]] = []

    for pkg in locked_packages:
        name = _normalize_pkg_name(pkg["name"])
        version = str(pkg["version"])
        source = pkg.get("source", {})
        locked_names.add(name)
        purl = f"pkg:pypi/{name}@{version}"
        bom_ref = f"{name}@{version}"
        is_editable = bool(source.get("editable")) or installed.get(name, {}).get("editable", False)
        non_pypi = _is_non_pypi_wheel(name, version, source)
        if non_pypi:
            non_pypi_packages.append(
                {"name": name, "version": version, "registry": str(source.get("registry", ""))}
            )
        if name not in installed and not is_editable:
            not_installed_from_lock.append({"name": name, "version": version})

        props = [
            {"name": "qrl:in_lockfile", "value": "true"},
            {"name": "qrl:installed", "value": str(name in installed).lower()},
            {"name": "qrl:editable", "value": str(is_editable).lower()},
            {"name": "qrl:non_pypi_wheel", "value": str(non_pypi).lower()},
        ]
        if source.get("registry"):
            props.append({"name": "qrl:registry", "value": str(source["registry"])})

        component: dict[str, Any] = {
            "type": "application" if is_editable else "library",
            "bom-ref": bom_ref,
            "name": name,
            "version": version,
            "purl": purl,
            "properties": props,
        }
        wheels = pkg.get("wheels", [])
        if wheels and isinstance(wheels, list) and isinstance(wheels[0], dict):
            raw_hash = str(wheels[0].get("hash", ""))
            if raw_hash.startswith("sha256:"):
                component["hashes"] = [{"alg": "SHA-256", "content": raw_hash.split(":", 1)[1]}]
        components.append(component)

        deps = []
        for dep in pkg.get("dependencies", []):
            dep_name = _normalize_pkg_name(dep["name"])
            dep_pkg = next(
                (p for p in locked_packages if _normalize_pkg_name(p["name"]) == dep_name), None
            )
            deps.append(f"{dep_name}@{dep_pkg['version']}" if dep_pkg else dep_name)
        dependencies.append({"ref": bom_ref, "dependsOn": sorted(set(deps))})

    unrepresented_installed: list[dict[str, str]] = []
    for norm, info in sorted(installed.items()):
        if norm not in locked_names:
            unrepresented_installed.append({"name": norm, "version": info["version"]})
            components.append(
                {
                    "type": "library",
                    "bom-ref": f"{norm}@{info['version']}",
                    "name": norm,
                    "version": info["version"],
                    "purl": f"pkg:pypi/{norm}@{info['version']}",
                    "properties": [
                        {"name": "qrl:in_lockfile", "value": "false"},
                        {"name": "qrl:installed", "value": "true"},
                        {"name": "qrl:unrepresented_in_lock", "value": "true"},
                    ],
                }
            )

    sbom_doc = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": quality_timestamp(),
            "component": {
                "type": "application",
                "name": "quantitative-rl-trading-system",
                "bom-ref": "quantitative-rl-trading-system",
            },
            "properties": [
                {"name": "qrl:lock_sha256", "value": lock_sha},
                {"name": "qrl:component_count", "value": str(len(components))},
                {
                    "name": "qrl:unrepresented_installed_count",
                    "value": str(len(unrepresented_installed)),
                },
            ],
        },
        "components": components,
        "dependencies": dependencies,
    }
    sbom_path = out / "sbom.cdx.json"
    write_quality_json(sbom_path, sbom_doc)
    scope_limited = bool(unrepresented_installed or non_pypi_packages)
    return {
        "status": "scope_limited" if scope_limited else "ok",
        "format": "CycloneDX-1.5",
        "sbom_path": str(sbom_path),
        "sbom_sha256": quality_file_sha256(sbom_path),
        "lock_sha256": lock_sha,
        "locked_count": len(locked_packages),
        "installed_count": len(installed),
        "component_count": len(components),
        "non_pypi_packages": non_pypi_packages,
        "unrepresented_installed": unrepresented_installed,
        "not_installed_from_lock": not_installed_from_lock,
    }
