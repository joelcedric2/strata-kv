#!/usr/bin/env python3
"""Hardware calibration microbenchmarks for StrataKV on dell-g5-15 (GTX 1050 Ti, PCIe Gen3, NVMe).

Measures:
  1. GPU GDDR5 device-to-device copy bandwidth (GB/s) and compute+memory triad (GB/s)
  2. PCIe Gen 3 Host-to-Device (H2D) & Device-to-Host (D2H) bandwidth: Pageable vs. Pinned
  3. NVMe sequential read throughput (GB/s) bypassing page cache via O_DIRECT (plus cached read)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import psutil
import torch

try:
    import pynvml
except ImportError:
    pynvml = None


def _sync_cuda() -> None:
    torch.cuda.synchronize()


def _bench_cuda_events(fn, warmup: int = 5, iters: int = 20) -> list[float]:
    """Return elapsed times in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    _sync_cuda()

    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        _sync_cuda()
        times_ms.append(start.elapsed_time(end))
    return times_ms


def _summarize_bw(nbytes_moved: int, times_ms: list[float]) -> dict:
    med_ms = statistics.median(times_ms)
    min_ms = min(times_ms)
    max_ms = max(times_ms)
    gb = nbytes_moved / 1e9
    return {
        "bytes_accounted": nbytes_moved,
        "median_ms": round(med_ms, 4),
        "min_ms": round(min_ms, 4),
        "max_ms": round(max_ms, 4),
        "median_gb_s": round(gb / (med_ms / 1e3), 3),
        "peak_gb_s": round(gb / (min_ms / 1e3), 3),
    }


def bench_gddr5(size_mb: int = 256, iters: int = 25) -> dict:
    """Measure GPU D2D copy and triad bandwidth on CUDA."""
    n_elems = (size_mb * 1024 * 1024) // 4
    src = torch.randn(n_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    extra = torch.ones_like(src)
    nbytes = src.numel() * src.element_size()

    # D2D copy reads `nbytes` from src and writes `nbytes` to dst -> 2 * nbytes DRAM traffic
    d2d_times = _bench_cuda_events(lambda: dst.copy_(src), warmup=5, iters=iters)
    d2d_dram = _summarize_bw(2 * nbytes, d2d_times)
    d2d_payload = _summarize_bw(nbytes, d2d_times)

    # Vector add (dst = src + extra): reads 2 arrays, writes 1 array -> 3 * nbytes DRAM traffic
    triad_times = _bench_cuda_events(
        lambda: torch.add(src, extra, out=dst), warmup=5, iters=iters
    )
    triad_dram = _summarize_bw(3 * nbytes, triad_times)

    del src, dst, extra
    torch.cuda.empty_cache()

    return {
        "buffer_mib": size_mb,
        "d2d_copy_dram_rw": d2d_dram,
        "d2d_copy_payload_only": d2d_payload,
        "vector_add_dram_rww": triad_dram,
    }


def bench_pcie(sizes_mb: list[int] | None = None, iters: int = 15) -> dict:
    """Measure PCIe H2D and D2H bandwidth for pageable and pinned host buffers."""
    if sizes_mb is None:
        sizes_mb = [16, 64, 256]

    results = {}
    for size_mb in sizes_mb:
        n_elems = (size_mb * 1024 * 1024) // 4
        nbytes = n_elems * 4
        gpu_buf = torch.empty(n_elems, dtype=torch.float32, device="cuda")

        host_pageable = torch.empty(n_elems, dtype=torch.float32, pin_memory=False)
        host_pageable.fill_(1.25)
        host_pinned = torch.empty(n_elems, dtype=torch.float32, pin_memory=True)
        host_pinned.fill_(1.25)

        h2d_pageable = _bench_cuda_events(
            lambda: gpu_buf.copy_(host_pageable, non_blocking=False),
            warmup=3,
            iters=iters,
        )
        d2h_pageable = _bench_cuda_events(
            lambda: host_pageable.copy_(gpu_buf, non_blocking=False),
            warmup=3,
            iters=iters,
        )
        h2d_pinned = _bench_cuda_events(
            lambda: gpu_buf.copy_(host_pinned, non_blocking=True),
            warmup=3,
            iters=iters,
        )
        d2h_pinned = _bench_cuda_events(
            lambda: host_pinned.copy_(gpu_buf, non_blocking=True),
            warmup=3,
            iters=iters,
        )

        results[f"{size_mb}_MiB"] = {
            "h2d_pageable": _summarize_bw(nbytes, h2d_pageable),
            "d2h_pageable": _summarize_bw(nbytes, d2h_pageable),
            "h2d_pinned": _summarize_bw(nbytes, h2d_pinned),
            "d2h_pinned": _summarize_bw(nbytes, d2h_pinned),
        }

        del gpu_buf, host_pageable, host_pinned
        torch.cuda.empty_cache()

    return results


def _drop_file_cache(fd: int, length: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)


def bench_nvme(test_dir: Path, file_mb: int = 512, block_mb: int = 4, iters: int = 3) -> dict:
    """Measure NVMe sequential read throughput using O_DIRECT (cold block read) and cached read."""
    total_bytes = file_mb * 1024 * 1024
    block_bytes = block_mb * 1024 * 1024
    test_dir.mkdir(parents=True, exist_ok=True)

    fd_tmp, tmp_path_str = tempfile.mkstemp(prefix="stratakv_nvme_bench_", dir=str(test_dir))
    tmp_path = Path(tmp_path_str)
    try:
        chunk = os.urandom(block_bytes)
        written = 0
        while written < total_bytes:
            to_write = min(block_bytes, total_bytes - written)
            os.write(fd_tmp, chunk[:to_write])
            written += to_write
        os.fsync(fd_tmp)
        _drop_file_cache(fd_tmp, total_bytes)
        os.close(fd_tmp)
        fd_tmp = -1

        direct_times_s: list[float] = []
        odirect_supported = True
        mm = mmap.mmap(-1, block_bytes)
        try:
            for _ in range(iters):
                try:
                    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECT)
                except OSError:
                    odirect_supported = False
                    break
                try:
                    reader = os.fdopen(fd, "rb", buffering=0)
                    t0 = time.perf_counter()
                    read_total = 0
                    while True:
                        n = reader.readinto(mm)
                        if not n:
                            break
                        read_total += n
                    t1 = time.perf_counter()
                    reader.close()
                    if read_total != total_bytes:
                        raise RuntimeError(
                            f"Short O_DIRECT read: {read_total} != {total_bytes}"
                        )
                    direct_times_s.append(t1 - t0)
                except Exception:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
        finally:
            mm.close()

        fadvise_times_s: list[float] = []
        buf = bytearray(block_bytes)
        for _ in range(iters):
            fd = os.open(tmp_path, os.O_RDONLY)
            _drop_file_cache(fd, total_bytes)
            with os.fdopen(fd, "rb", buffering=0) as f:
                t0 = time.perf_counter()
                while f.readinto(buf):
                    pass
                t1 = time.perf_counter()
            fadvise_times_s.append(t1 - t0)

        cached_times_s: list[float] = []
        for _ in range(iters):
            with open(tmp_path, "rb", buffering=0) as f:
                t0 = time.perf_counter()
                while f.readinto(buf):
                    pass
                t1 = time.perf_counter()
            cached_times_s.append(t1 - t0)

        gb = total_bytes / 1e9
        out = {
            "file_mib": file_mb,
            "block_mib": block_mb,
            "odirect_supported": odirect_supported,
            "fadvise_cold_read": {
                "median_s": round(statistics.median(fadvise_times_s), 4),
                "median_gb_s": round(gb / statistics.median(fadvise_times_s), 3),
                "peak_gb_s": round(gb / min(fadvise_times_s), 3),
            },
            "page_cache_warm_read": {
                "median_s": round(statistics.median(cached_times_s), 4),
                "median_gb_s": round(gb / statistics.median(cached_times_s), 3),
                "peak_gb_s": round(gb / min(cached_times_s), 3),
            },
        }
        if odirect_supported and direct_times_s:
            out["nvme_odirect_read"] = {
                "median_s": round(statistics.median(direct_times_s), 4),
                "median_gb_s": round(gb / statistics.median(direct_times_s), 3),
                "peak_gb_s": round(gb / min(direct_times_s), 3),
            }
        return out
    finally:
        if fd_tmp >= 0:
            try:
                os.close(fd_tmp)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def collect_system_info() -> dict:
    props = torch.cuda.get_device_properties(0)
    vm = psutil.virtual_memory()
    info = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gib": round(vm.total / (1024**3), 2),
        "ram_available_gib": round(vm.available / (1024**3), 2),
        "gpu_name": props.name,
        "gpu_cc": f"{props.major}.{props.minor}",
        "gpu_sm_count": props.multi_processor_count,
        "gpu_vram_mib": round(props.total_memory / (1024**2), 1),
    }
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
            info["pcie_gen_max"] = pynvml.nvmlDeviceGetMaxPcieLinkGeneration(handle)
            info["pcie_width_max"] = pynvml.nvmlDeviceGetMaxPcieLinkWidth(handle)
            info["pcie_gen_curr"] = pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle)
            info["pcie_width_curr"] = pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle)
            pynvml.nvmlShutdown()
        except Exception as exc:
            info["nvml_error"] = str(exc)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="StrataKV hardware microbenchmark suite")
    parser.add_argument(
        "--nvme-dir",
        type=Path,
        default=Path("/home/cedricjoel2/strata-kv/.bench_tmp"),
        help="Directory on target NVMe volume for temporary read test file",
    )
    parser.add_argument("--gddr5-mb", type=int, default=256)
    parser.add_argument("--nvme-mb", type=int, default=512)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is not available.")

    report = {
        "system": collect_system_info(),
        "gddr5": bench_gddr5(size_mb=args.gddr5_mb),
        "pcie": bench_pcie(sizes_mb=[16, 64, 256]),
        "nvme": bench_nvme(test_dir=args.nvme_dir, file_mb=args.nvme_mb),
    }

    try:
        if args.nvme_dir.exists() and not any(args.nvme_dir.iterdir()):
            args.nvme_dir.rmdir()
    except OSError:
        pass

    payload = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
