"""Bootstrap llama.cpp binaries and HF->GGUF converter into tools/llama.cpp/.

Reuses binaries on PATH if available; otherwise downloads official llama.cpp
release b13171 macOS ARM64 binaries and conversion modules via requests.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import platform
import shutil
import tarfile

import requests

LOGGER = logging.getLogger("deployment.setup_llamacpp")

LLAMA_TAG = "b13171"
MACOS_ARM64_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-macos-arm64.tar.gz"
SOURCE_TARBALL_URL = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_TAG}.tar.gz"


def ensure_llamacpp_tools(tools_dir: Path = Path("tools/llama.cpp")) -> dict[str, str]:
    """Ensure llama-server, llama-quantize, and convert_hf_to_gguf.py exist locally."""
    tools_dir.mkdir(parents=True, exist_ok=True)
    converter = tools_dir / "convert_hf_to_gguf.py"
    conversion_dir = tools_dir / "conversion"

    if not converter.exists() or not conversion_dir.exists():
        LOGGER.info("Downloading llama.cpp %s converter modules...", LLAMA_TAG)
        resp = requests.get(SOURCE_TARBALL_URL, timeout=120)
        resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
            for member in tf.getmembers():
                rel = Path(*Path(member.name).parts[1:])
                if rel.parts and (rel.parts[0] in ("conversion", "gguf-py") or str(rel) == "convert_hf_to_gguf.py"):
                    target = tools_dir / rel
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            target.write_bytes(extracted.read())

    server_bin = shutil.which("llama-server") or next(
        (str(p) for p in sorted(tools_dir.glob("*/llama-server")) if p.is_file()), None
    )
    quant_bin = shutil.which("llama-quantize") or next(
        (str(p) for p in sorted(tools_dir.glob("*/llama-quantize")) if p.is_file()), None
    )

    if (not server_bin or not quant_bin) and platform.system() == "Darwin" and platform.machine() == "arm64":
        LOGGER.info("Downloading official llama.cpp %s macOS ARM64 binaries...", LLAMA_TAG)
        resp = requests.get(MACOS_ARM64_URL, timeout=120)
        resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
            tf.extractall(tools_dir)
        server_bin = next(str(p) for p in sorted(tools_dir.glob("*/llama-server")) if p.is_file())
        quant_bin = next(str(p) for p in sorted(tools_dir.glob("*/llama-quantize")) if p.is_file())

    if not server_bin or not quant_bin:
        raise RuntimeError("llama-server / llama-quantize not found. Install llama.cpp or use macOS ARM64.")

    return {
        "llama_server": server_bin,
        "llama_quantize": quant_bin,
        "converter": str(converter),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    print(ensure_llamacpp_tools())
