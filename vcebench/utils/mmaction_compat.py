"""Compatibility helpers for MMAction2 installs used by VCEbench."""

from __future__ import annotations

import sys
import types
from typing import Any


def install_missing_drn_stub() -> None:
    """Stub the optional DRN localizer when a wheel omits its files.

    MMAction2 1.2.0 imports ``mmaction.models.localizers.drn.drn`` during
    ``register_all_modules()`` even though VCEbench only builds recognizers.
    Some JupyterHub wheels omit that optional localizer package. Providing a
    placeholder keeps registry initialization working without enabling DRN use.
    """

    package_name = "mmaction.models.localizers.drn"
    module_name = f"{package_name}.drn"
    if module_name in sys.modules:
        return

    package = types.ModuleType(package_name)
    package.__path__ = []  # type: ignore[attr-defined]

    module = types.ModuleType(module_name)

    class DRN:  # pragma: no cover - only used if an unsupported config asks for DRN.
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "MMAction2 DRN localizer is not available in this environment. "
                "VCEbench 3D recognizer configs do not require DRN."
            )

    module.DRN = DRN
    sys.modules[package_name] = package
    sys.modules[module_name] = module


def register_mmaction_modules_compat(*, init_default_scope: bool = True) -> None:
    """Register MMAction2 modules with a fallback for optional localizer gaps."""

    try:
        from mmaction.utils import register_all_modules
    except ImportError as exc:  # pragma: no cover - exercised in missing envs.
        raise RuntimeError("Missing dependency: mmaction2 is required for VCEbench 3D runs.") from exc

    try:
        register_all_modules(init_default_scope=init_default_scope)
    except ModuleNotFoundError as exc:
        if exc.name != "mmaction.models.localizers.drn":
            raise
        install_missing_drn_stub()
        register_all_modules(init_default_scope=init_default_scope)
