"""Make CUDA runtime DLLs discoverable by llama.dll on Windows.

The cu124 CUDA wheel of llama-cpp-python ships ``llama.dll`` which links
against CUDA runtime libraries (``cudart64_*.dll``, ``cublas64_*.dll``,
``cublasLt64_*.dll``, …).  Those DLLs are **not** bundled inside the wheel
and are **not** on the default Windows DLL search path, so the import
fails with ``ImportError: DLL load failed`` even though pip installed the
wheel successfully.

This module searches a set of well-known locations for those DLLs and:

1. Registers the directories via ``os.add_dll_directory`` (Python 3.8+),
   and
2. **Preloads** the critical DLLs (``cudart``, ``cublasLt``, ``cublas``)
   via ``ctypes.WinDLL`` with their absolute paths.

Step 2 is required because ``os.add_dll_directory`` alone is insufficient
on some Windows configurations — the loader still cannot resolve the
dependencies of ``llama.dll``.  Explicitly loading the DLLs first ensures
they are resident in the process before ``llama.dll`` is loaded.

The module is safe to call multiple times, is a no-op on non-Windows
platforms, and never raises — if no CUDA DLLs are found the import of
``llama_cpp`` will simply fail as before and the CPU fallback path
takes over.

Search order (all found dirs are added, highest version first):

1. ``%LOCALAPPDATA%\\Programs\\Ollama\\lib\\ollama\\cuda_v12``
   (Ollama ships a complete CUDA 12 runtime)
2. ``%LOCALAPPDATA%\\Programs\\Ollama\\lib\\ollama\\cuda_v11``
3. ``%ProgramFiles%\\NVIDIA GPU Computing Toolkit\\CUDA\\v*\\bin``
   (system-wide CUDA toolkit install)
4. ``%ProgramFiles(x86)%\\NVIDIA GPU Computing Toolkit\\CUDA\\v*\\bin``
5. ``%USERPROFILE%\\.local\\cuda\\v*\\bin``
   (user-local CUDA toolkit install)
6. ``%LOCALAPPDATA%\\NVIDIA\\CUDA\\v*\\bin``

No global PATH modification is performed.  The DLL directories are
registered per-process and are lost when the process exits.
"""

from __future__ import annotations

import os
import sys
from typing import List

# Directories that have already been registered (idempotency guard).
_registered: set[str] = set()

# Whether we have already attempted the search (avoids repeated disk I/O).
_searched = False

# DLL basenames that must be preloaded (in dependency order: runtime first,
# then BLAS libraries).  The loader will find the versioned variant
# (e.g. cudart64_12.dll) in the registered directories.
_PRELOAD_NAMES = ("cudart64", "cublasLt64", "cublas64")


def _candidate_dirs() -> List[str]:
    """Return a list of directories that may contain CUDA runtime DLLs."""
    if sys.platform != "win32":
        return []

    dirs: List[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        norm = os.path.normcase(os.path.normpath(path))
        if norm not in seen and os.path.isdir(path):
            seen.add(norm)
            dirs.append(path)

    localappdata = os.environ.get("LOCALAPPDATA", "")
    programfiles = os.environ.get("ProgramFiles", "")
    programfiles_x86 = os.environ.get("ProgramFiles(x86)", "")
    userprofile = os.environ.get("USERPROFILE", "")

    # 1-2: Ollama's bundled CUDA runtime (most common on Windows dev machines)
    if localappdata:
        for cuda_ver in ("cuda_v12", "cuda_v11"):
            _add(os.path.join(localappdata, "Programs", "Ollama", "lib", "ollama", cuda_ver))

    # 3-4: System-wide NVIDIA CUDA toolkit
    for pf in (programfiles, programfiles_x86):
        if not pf:
            continue
        cuda_root = os.path.join(pf, "NVIDIA GPU Computing Toolkit", "CUDA")
        if os.path.isdir(cuda_root):
            try:
                for entry in sorted(os.listdir(cuda_root), reverse=True):
                    _add(os.path.join(cuda_root, entry, "bin"))
            except OSError:
                pass

    # 5: User-local CUDA toolkit
    if userprofile:
        local_cuda = os.path.join(userprofile, ".local", "cuda")
        if os.path.isdir(local_cuda):
            try:
                for entry in sorted(os.listdir(local_cuda), reverse=True):
                    _add(os.path.join(local_cuda, entry, "bin"))
            except OSError:
                pass

    # 6: LOCALAPPDATA NVIDIA CUDA
    if localappdata:
        nvidia_cuda = os.path.join(localappdata, "NVIDIA", "CUDA")
        if os.path.isdir(nvidia_cuda):
            try:
                for entry in sorted(os.listdir(nvidia_cuda), reverse=True):
                    _add(os.path.join(nvidia_cuda, entry, "bin"))
            except OSError:
                pass

    return dirs


def _preload_cuda_dlls(dirs: List[str]) -> None:
    """Preload critical CUDA DLLs via ctypes.WinDLL with absolute paths.

    ``os.add_dll_directory`` alone is insufficient on some Windows
    configurations — the loader still cannot resolve llama.dll's
    dependencies.  Explicitly loading the DLLs first ensures they are
    resident in the process before llama.dll is loaded.
    """
    if sys.platform != "win32":
        return
    import ctypes

    for base in _PRELOAD_NAMES:
        for d in dirs:
            # Try versioned variants (e.g. cudart64_12.dll) and the
            # unversioned name (cudart64.dll).
            candidates = []
            try:
                for f in sorted(os.listdir(d), reverse=True):
                    if f.lower().startswith(base.lower()) and f.lower().endswith(".dll"):
                        candidates.append(os.path.join(d, f))
            except OSError:
                continue
            # Also try the exact unversioned name.
            candidates.append(os.path.join(d, base + ".dll"))
            for path in candidates:
                if not os.path.isfile(path):
                    continue
                try:
                    ctypes.WinDLL(path)
                    break  # loaded successfully, try next base name
                except OSError:
                    continue


def ensure_cuda_dll_dirs() -> List[str]:
    """Register CUDA runtime DLL directories and preload critical DLLs.

    Returns the list of directories that were successfully registered.
    Returns an empty list on non-Windows platforms or when no CUDA
    runtime DLLs are found.  Never raises.
    """
    global _searched
    if sys.platform != "win32":
        return []
    if _searched:
        return list(_registered)

    _searched = True
    for d in _candidate_dirs():
        if d in _registered:
            continue
        try:
            os.add_dll_directory(d)
            _registered.add(d)
        except (OSError, AttributeError):
            # add_dll_directory may not exist (Python < 3.8) or the
            # directory may have been removed between check and call.
            pass

    # Preload critical DLLs so they are resident before llama.dll loads.
    if _registered:
        _preload_cuda_dlls(list(_registered))

    return list(_registered)
