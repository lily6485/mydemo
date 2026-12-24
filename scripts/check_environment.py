#!/usr/bin/env python3
"""Report required/optional analysis dependencies without modifying the environment."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys

REQUIRED = ["numpy", "pandas", "scipy", "scikit-learn", "PyYAML", "mne"]
OPTIONAL = ["mne-connectivity", "matplotlib", "pytest", "ruff"]


def inspect(names: list[str]) -> dict[str, str | None]:
    found = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def main() -> None:
    required, optional = inspect(REQUIRED), inspect(OPTIONAL)
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "required_packages": required,
        "optional_packages": optional,
        "required_ready": all(v is not None for v in required.values()),
        "connectivity_ready": optional["mne-connectivity"] is not None,
        "note": "Dependency presence does not establish data availability or confirmatory preprocessing readiness.",
    }
    print(json.dumps(report, indent=2))
    if not report["required_ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
