from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path


_LOCAL_NATIVE_DIR = str(Path(__file__).resolve().parent)
if _LOCAL_NATIVE_DIR in __path__:
    __path__.remove(_LOCAL_NATIVE_DIR)
__path__.insert(0, _LOCAL_NATIVE_DIR)


def _native_candidates() -> list[Path]:
    local_dir = Path(_LOCAL_NATIVE_DIR)
    repo_root = local_dir.parents[1]
    candidates: list[Path] = []
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        candidates.append(local_dir / f"_wvs_core{suffix}")
        candidates.extend(sorted(repo_root.glob(f"build/*/cpp/_wvs_core{suffix}"), reverse=True))
    return candidates


def _load_local_native():
    for candidate in _native_candidates():
        if not candidate.exists():
            continue
        spec = importlib.util.spec_from_file_location(f"{__name__}._wvs_core", candidate)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except ImportError:
            sys.modules.pop(spec.name, None)
            continue
        return module
    return None


try:
    _wvs_core = _load_local_native()
    if _wvs_core is None:
        from . import _wvs_core
except ImportError:  # pragma: no cover - exercised when native extension is not built.
    _wvs_core = None


def require_native_backend():
    if _wvs_core is None:
        raise RuntimeError(
            "C++ env backend is not available. Reinstall with native build support "
            "or use env_backend='python'."
        )
    return _wvs_core


__all__ = ["_wvs_core", "require_native_backend"]
