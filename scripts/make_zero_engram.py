#!/usr/bin/env python3
"""Create a sparse, header-valid zeroed Engram GGUF file for extreme Phase 2 ablation.

Copies the exact GGUF header + tensor descriptor from Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
and truncates the file to the original byte size so the tensor data region is all 0x00.
In GGML_TYPE_IQ4_NL, every 18-byte block starts with fp16 scale `d`; when all bytes are 0x00,
d = 0.0 and every dequantized Engram weight equals exact 0.0 while using ~4 KB on ext4.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

from rich.console import Console

console = Console()
DEFAULT_SRC = Path(
    "/mnt/data2/llm-store/gguf/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
)
DEFAULT_DST = Path(
    "/mnt/data2/llm-store/gguf/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-ZERO.gguf_file"
)


def parse_gguf_data_start(path: Path) -> tuple[int, int, str]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        fmts = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
        }

        def read_val(vt: int):
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [read_val(et) for _ in range(cnt)]
            fmt = fmts[vt]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        alignment = 32
        for _ in range(n_kv):
            k = read_str()
            (vt,) = struct.unpack("<I", f.read(4))
            v = read_val(vt)
            if k == "general.alignment":
                alignment = int(v)

        tensor_names: list[str] = []
        for _ in range(n_tensors):
            tname = read_str()
            tensor_names.append(tname)
            (ndims,) = struct.unpack("<I", f.read(4))
            _dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            _ttype, _toffset = struct.unpack("<IQ", f.read(12))

        header_end = f.tell()
        data_start = ((header_end + alignment - 1) // alignment) * alignment
        return data_start, path.stat().st_size, ",".join(tensor_names)


def make_zero_engram(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> Path:
    if not src.exists():
        raise FileNotFoundError(f"Source Engram GGUF not found: {src}")
    data_start, total_size, tnames = parse_gguf_data_start(src)

    with open(src, "rb") as fin:
        header_bytes = fin.read(data_start)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    with open(dst, "wb") as fout:
        fout.write(header_bytes)
        fout.truncate(total_size)

    st = os.stat(dst)
    # Verify data start + mid + tail are all zero
    with open(dst, "rb") as fchk:
        fchk.seek(data_start)
        assert fchk.read(64) == b"\x00" * 64
        fchk.seek(total_size // 2)
        assert fchk.read(64) == b"\x00" * 64
        fchk.seek(total_size - 64)
        assert fchk.read(64) == b"\x00" * 64

    console.print(
        f"[bold green]Created zeroed sparse Engram GGUF:[/bold green] {dst}\n"
        f"  tensor={tnames} | header={data_start} B | logical={total_size / 1e9:.2f} GB | "
        f"physical_disk={st.st_blocks * 512 / 1024:.1f} KiB"
    )
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate zeroed sparse Engram GGUF for ablation")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    args = parser.parse_args()
    make_zero_engram(args.src, args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
