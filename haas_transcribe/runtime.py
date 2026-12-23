"""Locate a usable Haas runtime/model and inspect ONNX Runtime providers.

Portable discovery order (no machine-specific paths):
  1. explicit CLI argument
  2. environment variable (HAAS_MODEL_DIR / HASS_MODEL_DIR, HAAS_RUNTIME_DIR / HASS_RUNTIME_DIR)
  3. project-local ``models/`` and vendored ``haas_runtime/``
  4. sibling ``Haas-ja-v1.5-ONNX/`` and ``Haas-ASR/`` checkouts
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL_DIR_NAMES = ("Haas-ja-v1.5-fp16", "Haas-ja-v1.5-int8")

_DLL_HANDLES: list[object] = []


def register_nvidia_dll_dirs() -> list[str]:
    """Expose CUDA/cuDNN DLLs installed via pip (nvidia-*-cu12) to onnxruntime-gpu."""
    if os.name != "nt":
        return []
    added: list[str] = []
    base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not base.is_dir():
        return added
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for bin_dir in sorted(base.glob("*/bin")):
        if not bin_dir.is_dir():
            continue
        s = str(bin_dir)
        if s not in path_parts:
            os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
            path_parts.insert(0, s)
        try:
            _DLL_HANDLES.append(os.add_dll_directory(s))
        except (AttributeError, OSError):
            pass
        added.append(s)
    return added


register_nvidia_dll_dirs()
MODEL_ENV_VARS = ("HAAS_MODEL_DIR", "HASS_MODEL_DIR", "MODEL_DIR")
RUNTIME_ENV_VARS = ("HAAS_RUNTIME_DIR", "HASS_RUNTIME_DIR")


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def exe_root() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def project_root() -> Path:
    if is_frozen():
        bundle = getattr(sys, "_MEIPASS", None)
        if bundle:
            return Path(bundle)
        return exe_root()
    return Path(__file__).resolve().parent.parent


def is_valid_model_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "encoder.onnx").is_file()
        and (path / "config.json").is_file()
        and (path / "encoder_weights.bin").is_file()
        and (path / "decoder.bin").is_file()
        and (path / "tokenizer.json").is_file()
    )


def _add_model_root(candidates: list[Path], base: Path) -> None:
    candidates.append(base)
    for name in MODEL_DIR_NAMES:
        candidates.append(base / name)


def _model_candidates(explicit: str | os.PathLike | None) -> list[Path]:
    candidates: list[Path] = []
    if explicit:
        p = Path(explicit).expanduser()
        _add_model_root(candidates, p)
    for env in MODEL_ENV_VARS:
        value = os.environ.get(env)
        if value:
            _add_model_root(candidates, Path(value).expanduser())
    root = project_root()
    exe_dir = exe_root()
    for base in (root, exe_dir):
        _add_model_root(candidates, base / "models")
        _add_model_root(candidates, base / "haas_models")
    for base in (root.parent / "Haas-ja-v1.5-ONNX", root.parent / "models"):
        for name in MODEL_DIR_NAMES:
            candidates.append(base / name)
    for models_root in (root / "models", exe_dir / "models", exe_dir / "haas_models", root.parent / "Haas-ja-v1.5-ONNX"):
        if models_root.is_dir():
            for enc in sorted(models_root.rglob("encoder.onnx")):
                candidates.append(enc.parent)
    return candidates


def resolve_model_dir(explicit: str | os.PathLike | None = None) -> Path:
    candidates = _model_candidates(explicit)
    for cand in candidates:
        if is_valid_model_dir(cand):
            return cand.resolve()
    raise RuntimeError(
        "Haas ONNX model directory not found.\n"
        "  Pass --haas_model_dir (or --model_name_or_path) or set HAAS_MODEL_DIR,\n"
        "  or put Haas-ja-v1.5-fp16 / Haas-ja-v1.5-int8 under models/.\n"
        "  Download: https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX\n"
        f"  Searched: {[str(c) for c in candidates]}"
    )


def _runtime_base(path: Path) -> Path | None:
    if (path / "ondevice" / "onnx" / "run.py").is_file():
        return path
    if path.name == "ondevice" and (path / "onnx" / "run.py").is_file():
        return path.parent
    return None


def resolve_runtime_dir(explicit: str | os.PathLike | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for env in RUNTIME_ENV_VARS:
        value = os.environ.get(env)
        if value:
            candidates.append(Path(value).expanduser())
    root = project_root()
    candidates.append(root / "haas_runtime")
    candidates.append(exe_root() / "haas_runtime")
    candidates.append(root.parent / "Haas-ASR")
    for cand in candidates:
        base = _runtime_base(cand)
        if base is not None:
            return base.resolve()
    raise RuntimeError(
        "Haas runtime not found.\n"
        "  Pass --haas_runtime_dir or set HAAS_RUNTIME_DIR to a Haas-ASR checkout,\n"
        "  or keep the vendored haas_runtime/ folder next to this project.\n"
        f"  Searched: {[str(c) for c in candidates]}"
    )


def ensure_runtime_on_path(explicit: str | os.PathLike | None = None) -> Path:
    base = resolve_runtime_dir(explicit)
    path_str = str(base)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    return base


def normalize_provider(provider: str | None, device: str | None = None) -> str:
    if provider and provider.strip():
        return provider.strip().lower()
    device_norm = (device or "").strip().lower()
    if device_norm in ("cpu", "none"):
        return "cpu"
    return "auto"


AUTO_PREFERENCE = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "OpenVINOExecutionProvider",
    "QNNExecutionProvider",
    "XnnpackExecutionProvider",
    "CPUExecutionProvider",
)

PROVIDER_PACKAGES = {
    "CUDAExecutionProvider": "onnxruntime-gpu (NVIDIA CUDA)",
    "DmlExecutionProvider": "onnxruntime-directml (Windows AMD / Intel / NVIDIA)",
    "OpenVINOExecutionProvider": "onnxruntime-openvino (Intel CPU/GPU)",
    "QNNExecutionProvider": "onnxruntime-qnn (Qualcomm NPU)",
    "CoreMLExecutionProvider": "onnxruntime CoreML (macOS)",
    "CPUExecutionProvider": "onnxruntime (CPU)",
}


def detect_gpu() -> dict:
    """Best-effort GPU name / dedicated VRAM (MiB) detection on Windows."""
    info: dict = {"name": "", "vram_mb": None, "source": ""}
    if os.name != "nt":
        return info
    try:
        import subprocess

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, creationflags=flags,
        )
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        if r.returncode == 0 and lines:
            parts = [p.strip() for p in lines[0].split(",")]
            if len(parts) >= 2:
                info["name"] = parts[0]
                try:
                    info["vram_mb"] = int(float(parts[1]))
                except ValueError:
                    pass
                info["source"] = "nvidia-smi"
                return info
    except Exception:
        pass
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        best: tuple[str, int] | None = None
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as key:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(key, i)
                except OSError:
                    break
                i += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(key, sub) as sk:
                        try:
                            qw, _ = winreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")
                        except OSError:
                            qw = 0
                        try:
                            desc, _ = winreg.QueryValueEx(sk, "DriverDesc")
                        except OSError:
                            desc = ""
                        mem = int(qw) if qw else 0
                        if mem > 0 and (best is None or mem > best[1]):
                            best = (str(desc), mem)
                except OSError:
                    continue
        if best:
            info["name"] = best[0]
            info["vram_mb"] = int(best[1] // (1024 * 1024))
            info["source"] = "winreg"
    except Exception:
        pass
    return info


def available_providers() -> list[str]:
    import onnxruntime as ort

    return list(ort.get_available_providers())


def auto_chosen_providers(available: list[str]) -> list[str]:
    chosen = [p for p in AUTO_PREFERENCE if p in available]
    return chosen or ["CPUExecutionProvider"]


def doctor() -> str:
    lines: list[str] = []
    lines.append(f"project root : {project_root()}")
    lines.append(f"python       : {sys.version.split()[0]} ({sys.executable})")
    for mod_name, label in (("numpy", "numpy"), ("av", "av (PyAV)")):
        try:
            mod = __import__(mod_name)
            lines.append(f"{label:<13}: {getattr(mod, '__version__', 'ok')}")
        except Exception as exc:
            lines.append(f"{label:<13}: MISSING ({exc})")
    try:
        import onnxruntime as ort

        lines.append(f"onnxruntime  : {ort.__version__}")
        providers = list(ort.get_available_providers())
        lines.append(f"providers    : {providers}")
        gpu = [p for p in providers if p != "CPUExecutionProvider"]
        if gpu:
            desc = ", ".join(f"{p} [{PROVIDER_PACKAGES.get(p, p)}]" for p in gpu)
            lines.append(f"gpu provider : {desc}")
        else:
            lines.append("gpu provider : NONE (CPU only)")
            lines.append("               NVIDIA:           pip install onnxruntime-gpu")
            lines.append("               Windows AMD/Intel: pip install onnxruntime-directml")
    except Exception as exc:
        lines.append(f"onnxruntime  : MISSING ({exc})")
    gpu = detect_gpu()
    if gpu.get("name"):
        lines.append(f"gpu device   : {gpu['name']} ({gpu.get('vram_mb')} MiB, {gpu.get('source')})")
    for label, fn in (("model dir", resolve_model_dir), ("runtime dir", resolve_runtime_dir)):
        try:
            lines.append(f"{label:<13}: {fn()}")
        except Exception as exc:
            lines.append(f"{label:<13}: NOT FOUND ({exc})")
    return "\n".join(lines)
