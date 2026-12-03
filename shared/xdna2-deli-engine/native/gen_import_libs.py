"""Generate MSVC .def and .lib import libraries from shipped FLM & XRT DLLs."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path


def list_pe_exports(dll_path: Path) -> list[str]:
    data = dll_path.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe : pe + 4] == b"PE\x00\x00"
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    osize = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    exp_rva = struct.unpack_from("<I", data, opt + (112 if magic == 0x20B else 96))[0]
    if exp_rva == 0:
        return []
    sec = opt + osize
    secs = [struct.unpack_from("<IIII", data, sec + i * 40 + 8) for i in range(nsec)]

    def r2o(rva: int) -> int:
        for vs, va, rs, ro in secs:
            if va <= rva < va + max(vs, rs):
                return ro + (rva - va)
        raise ValueError(f"RVA {rva:#x} not found")

    eo = r2o(exp_rva)
    n = struct.unpack_from("<I", data, eo + 24)[0]
    nr = r2o(struct.unpack_from("<I", data, eo + 32)[0])
    out: list[str] = []
    for i in range(n):
        no = r2o(struct.unpack_from("<I", data, nr + i * 4)[0])
        end = data.index(b"\x00", no)
        out.append(data[no:end].decode("ascii", errors="replace"))
    return out


def build_import_lib(dll_path: Path, out_dir: Path, filter_fn) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = dll_path.stem
    def_path = out_dir / f"{stem}.def"
    lib_path = out_dir / f"{stem}.lib"
    syms = [s for s in list_pe_exports(dll_path) if filter_fn(s)]
    lines = [f'LIBRARY "{dll_path.name}"', "EXPORTS"]
    for s in syms:
        lines.append(f"    {s}")
    def_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    subprocess.run(
        ["lib.exe", "/NOLOGO", "/MACHINE:X64", f"/DEF:{def_path}", f"/OUT:{lib_path}"],
        check=True,
    )
    print(f"Generated {lib_path.name} ({len(syms)} symbols)")
    return lib_path


def main() -> None:
    flm_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])

    # xrt_coreutil.dll: export xrt::device, xrt::run, xrt::bo, xrt::ext::bo
    xrt_dll = Path(r"C:\Windows\System32\xrt_coreutil.dll")
    build_import_lib(
        xrt_dll,
        out_dir,
        lambda s: any(
            k in s
            for k in (
                "device@xrt@@",
                "run@xrt@@",
                "bo@xrt@@",
                "bo@ext@xrt@@",
                "runlist@xrt@@",
            )
        )
        and "xrt_core" not in s
        and "detail" not in s,
    )

    # lm_head.dll: npu_xclbin_manager, npu_app_manager, npu_app, npu_sequence, buffer, bo::sync
    build_import_lib(
        flm_dir / "lm_head.dll",
        out_dir,
        lambda s: (
            any(
                k in s
                for k in (
                    "npu_xclbin_manager@@",
                    "npu_app_manager@@",
                    "npu_app@@",
                    "npu_sequence@@",
                    "buffer@E",
                    "buffer@Vbfloat16_t",
                    "@bytes@@",
                    "sync@bo@xrt@@",
                )
            )
            and not s.startswith("??$?0")
            and not s.startswith("??$_")
            and "LMHead" not in s
            and "??_7" not in s
        ),
    )

    # nanbeige_npu.dll: ONLY the create_run overloads not in lm_head.dll
    build_import_lib(
        flm_dir / "nanbeige_npu.dll",
        out_dir,
        lambda s: "create_run@" in s and "npu_app@@" in s
        and (
            "AEAV?$buffer@Vbfloat16_t@biovault@@@@AEAV1@AEAV1@@npu_app@@" in s
            or "AEAV?$buffer@Vbfloat16_t@biovault@@@@AEAV?$buffer@E@@@npu_app@@" in s
        ),
    )

    # gemm.dll: Gemm class (including ??0Gemm@@ and ??1Gemm@@)
    build_import_lib(
        flm_dir / "gemm.dll",
        out_dir,
        lambda s: "Gemm@@" in s and "Impl" not in s,
    )

    # dequant.dll: Dequant::Impl::generate_dequant_q4_1_seq (doesn't touch config!)
    build_import_lib(
        flm_dir / "dequant.dll",
        out_dir,
        lambda s: "generate_dequant_q4_1_seq@Impl@Dequant@@" in s
        or "generate_dequant_q80_packed_in_q4nx_seq@Impl@Dequant@@" in s,
    )

    # d3_npu.dll: npu_sequence::rtp_write + create_run(bf16, bf16, u8) for mm_rtm2_glu.xclbin
    build_import_lib(
        flm_dir / "d3_npu.dll",
        out_dir,
        lambda s: "rtp_write@npu_sequence@@" in s
        or (
            "create_run@" in s
            and "npu_app@@" in s
            and "AEAV?$buffer@Vbfloat16_t@biovault@@@@AEAV1@AEAV?$buffer@E@@@npu_app@@" in s
        ),
    )


if __name__ == "__main__":
    main()
