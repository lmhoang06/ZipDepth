#!/usr/bin/env python3
"""
Standardized Jetson TensorRT Edge Benchmark (Latency, FPS, Power, Energy/Frame).

Compatible with:
  - Jetson Nano 4GB (JetPack 4.5, Python 3.6, TensorRT 7.1.3, POM_5V_IN)
  - Jetson Xavier / Orin (JetPack 5.x/6.x, Python 3.8+, TensorRT 8.x/10.x, VDD_IN)

Zero third-party dependencies (Python 3.6+ standard library only).

Protocol:
  1. Records device, JetPack/L4T, nvpmodel, and TensorRT versions.
  2. Measures steady-state idle board power and GPU temperature via tegrastats.
  3. Optionally builds FP16 TensorRT engines from ONNX files.
  4. Benchmarks each engine with identical warmup, duration, and thermal cooldown:
       - Trims tegrastats warmup ramp samples so power reflects steady-state load.
       - Reports GPU Compute median/mean latency, Host median latency, FPS,
         average board power (W), total energy (mJ/frame), dynamic energy above
         idle (mJ/frame), peak GPU temp (C), and engine size (MB).
  5. Prints a formatted summary table and writes a reproducible JSON report.

Example (on Jetson Nano 4GB):
  sudo python3 benchmark_jetson_trt.py \\
      --engines ZipDepth-Base=zipdepth_base_fp16.engine \\
                ZipDepth-RepViT-m0.9=repvit_m0_9_fp16.engine \\
      --warmup-ms 5000 --duration 30 --idle-duration 10 --cooldown 10 \\
      --output jetson_nano_benchmark.json
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time


DEFAULT_TRTEXEC = "/usr/src/tensorrt/bin/trtexec"


def run_cmd(cmd, timeout=None):
    """Run a command and return (returncode, combined_stdout_stderr)."""
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout or ""


def read_text_file(path):
    try:
        with open(path, "r") as f:
            return f.read().replace("\x00", "").strip()
    except Exception:
        return ""


def get_system_info(trtexec_path):
    """Collect Jetson hardware, JetPack, nvpmodel, and TensorRT metadata."""
    info = {
        "device_model": read_text_file("/proc/device-tree/model") or "unknown",
        "l4t_release": read_text_file("/etc/nv_tegra_release").splitlines()[0]
        if read_text_file("/etc/nv_tegra_release")
        else "unknown",
        "nvpmodel": "unknown",
        "tensorrt_version": "unknown",
        "trtexec": trtexec_path,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    try:
        rc, out = run_cmd(["nvpmodel", "-q"], timeout=5)
        if rc == 0:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            info["nvpmodel"] = " | ".join(lines[:2])
    except Exception:
        pass

    try:
        rc, out = run_cmd(
            ["dpkg-query", "-W", "-f=${Version}", "tensorrt"], timeout=5
        )
        if rc == 0 and out.strip():
            info["tensorrt_version"] = out.strip()
    except Exception:
        pass

    return info


def get_trt_major_version(trt_version_str):
    m = re.match(r"(\d+)", trt_version_str or "")
    return int(m.group(1)) if m else 8


def build_engine_from_onnx(trtexec_path, onnx_path, engine_path, fp16, workspace_mb, trt_major):
    """Build a TensorRT engine from ONNX using trtexec."""
    cmd = [
        trtexec_path,
        "--onnx={}".format(onnx_path),
        "--saveEngine={}".format(engine_path),
    ]
    if trt_major <= 7:
        cmd.append("--explicitBatch")
        cmd.append("--workspace={}".format(workspace_mb))
    elif trt_major == 8:
        cmd.append("--workspace={}".format(workspace_mb))
    else:
        cmd.append("--memPoolSize=workspace:{}M".format(workspace_mb))

    if fp16:
        cmd.append("--fp16")

    print("[Build] Running: {}".format(" ".join(cmd)))
    rc, out = run_cmd(cmd)
    if rc != 0 or not os.path.isfile(engine_path):
        print(out[-2000:])
        raise RuntimeError("Failed to build TensorRT engine from {}".format(onnx_path))
    size_mb = os.path.getsize(engine_path) / (1024.0 * 1024.0)
    print("[Build] Saved {} ({:.2f} MB)".format(engine_path, size_mb))
    return engine_path


def parse_tegrastats(text, trim_head=0, trim_tail=0):
    """Parse power (mW), GPU temp (C), and RAM (MB) from tegrastats output."""
    rail_patterns = [
        ("POM_5V_IN", re.compile(r"POM_5V_IN\s+(\d+)(?:mW)?/")),
        ("VDD_IN", re.compile(r"VDD_IN\s+(\d+)(?:mW)?/")),
        ("VDD_SYS_GPU", re.compile(r"VDD_SYS_GPU\s+(\d+)(?:mW)?/")),
    ]
    temp_pat = re.compile(r"GPU@([0-9.]+)C")
    ram_pat = re.compile(r"RAM\s+(\d+)/(\d+)MB")

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if trim_head > 0 or trim_tail > 0:
        end_idx = len(lines) - trim_tail if trim_tail > 0 else len(lines)
        if end_idx > trim_head:
            lines = lines[trim_head:end_idx]

    rail_name = None
    power_mw = []
    gpu_temps = []
    ram_used = []
    ram_total = None

    for ln in lines:
        for name, pat in rail_patterns:
            m = pat.search(ln)
            if m:
                if rail_name is None:
                    rail_name = name
                if name == rail_name:
                    power_mw.append(float(m.group(1)))
                break
        mt = temp_pat.search(ln)
        if mt:
            gpu_temps.append(float(mt.group(1)))
        mr = ram_pat.search(ln)
        if mr:
            ram_used.append(float(mr.group(1)))
            ram_total = float(mr.group(2))

    def _avg(vals):
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "power_rail": rail_name or "unknown",
        "num_samples": len(power_mw),
        "power_avg_mw": round(_avg(power_mw), 2),
        "power_avg_w": round(_avg(power_mw) / 1000.0, 3),
        "power_max_mw": round(max(power_mw), 2) if power_mw else 0.0,
        "gpu_temp_avg_c": round(_avg(gpu_temps), 2),
        "gpu_temp_max_c": round(max(gpu_temps), 2) if gpu_temps else 0.0,
        "ram_avg_mb": round(_avg(ram_used), 1),
        "ram_total_mb": ram_total or 0.0,
    }


def parse_trtexec_output(text):
    """Parse GPU Compute, Host, End-to-End latencies and throughput (TRT 7.x & 8+/10+)."""
    res = {
        "gpu_median_ms": None,
        "gpu_mean_ms": None,
        "gpu_p99_ms": None,
        "host_median_ms": None,
        "host_mean_ms": None,
        "e2e_median_ms": None,
        "throughput_qps": None,
    }

    # --- TRT 8.x / 10.x single-line format ---
    m_gpu_line = re.search(r"GPU Compute Time:([^\n]+)", text)
    if m_gpu_line:
        seg = m_gpu_line.group(1)
        m = re.search(r"median\s*=\s*([0-9.]+)\s*ms", seg)
        if m:
            res["gpu_median_ms"] = float(m.group(1))
        m = re.search(r"mean\s*=\s*([0-9.]+)\s*ms", seg)
        if m:
            res["gpu_mean_ms"] = float(m.group(1))
        m = re.search(r"percentile\(99%\)\s*=\s*([0-9.]+)\s*ms", seg)
        if m:
            res["gpu_p99_ms"] = float(m.group(1))

    m_host_line = re.search(r"Host Latency:([^\n]+)", text)
    if m_host_line:
        seg = m_host_line.group(1)
        m = re.search(r"median\s*=\s*([0-9.]+)\s*ms", seg)
        if m:
            res["host_median_ms"] = float(m.group(1))
        m = re.search(r"mean\s*=\s*([0-9.]+)\s*ms", seg)
        if m:
            res["host_mean_ms"] = float(m.group(1))

    m_qps = re.search(r"Throughput:\s*([0-9.]+)\s*qps", text)
    if m_qps:
        res["throughput_qps"] = float(m_qps.group(1))

    # --- TRT 7.x multi-line section format ---
    if res["gpu_median_ms"] is None or res["host_median_ms"] is None:
        section = None
        for ln in text.splitlines():
            if re.search(r"\]\s+Host Latency\s*$", ln):
                section = "host"
                continue
            if re.search(r"\]\s+GPU Compute\s*$", ln):
                section = "gpu"
                continue
            if re.search(r"\]\s+(Enqueue Time|H2D Latency|D2H Latency|Total Host Walltime)", ln):
                section = "other"
                continue

            if section == "gpu":
                m = re.search(r"\]\s+median:\s*([0-9.]+)\s*ms", ln)
                if m:
                    res["gpu_median_ms"] = float(m.group(1))
                m = re.search(r"\]\s+mean:\s*([0-9.]+)\s*ms", ln)
                if m:
                    res["gpu_mean_ms"] = float(m.group(1))
                m = re.search(r"\]\s+percentile:\s*([0-9.]+)\s*ms", ln)
                if m:
                    res["gpu_p99_ms"] = float(m.group(1))
            elif section == "host":
                m = re.search(
                    r"\]\s+median:\s*([0-9.]+)\s*ms(?:\s*\(end to end\s*([0-9.]+)\s*ms\))?",
                    ln,
                )
                if m:
                    res["host_median_ms"] = float(m.group(1))
                    if m.group(2):
                        res["e2e_median_ms"] = float(m.group(2))
                m = re.search(r"\]\s+mean:\s*([0-9.]+)\s*ms", ln)
                if m:
                    res["host_mean_ms"] = float(m.group(1))

    return res


def start_tegrastats(interval_ms, logfile):
    """Launch tegrastats in its own process group so termination is clean."""
    if os.path.exists(logfile):
        os.remove(logfile)
    proc = subprocess.Popen(
        ["tegrastats", "--interval", str(interval_ms), "--logfile", logfile],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    time.sleep(0.5)
    return proc


def stop_tegrastats(proc):
    """Terminate tegrastats cleanly."""
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    time.sleep(0.2)


def measure_idle(duration_s, interval_ms):
    """Measure steady-state idle board power and GPU temperature."""
    if duration_s <= 0:
        return {"power_rail": "none", "num_samples": 0, "power_avg_mw": 0.0, "power_avg_w": 0.0, "gpu_temp_avg_c": 0.0}

    print("\n[Idle] Measuring idle baseline for {}s...".format(duration_s))
    fd, log_path = tempfile.mkstemp(prefix="tegra_idle_", suffix=".log")
    os.close(fd)
    proc = start_tegrastats(interval_ms, log_path)
    try:
        time.sleep(duration_s)
    finally:
        stop_tegrastats(proc)

    text = read_text_file(log_path)
    try:
        os.remove(log_path)
    except Exception:
        pass

    stats = parse_tegrastats(text, trim_head=2, trim_tail=1)
    print(
        "[Idle] rail={} | n={} | avg={:.1f} mW ({:.2f} W) | GPU={:.1f} C".format(
            stats["power_rail"],
            stats["num_samples"],
            stats["power_avg_mw"],
            stats["power_avg_w"],
            stats["gpu_temp_avg_c"],
        )
    )
    return stats


def benchmark_engine(name, engine_path, trtexec_path, warmup_ms, duration_s, interval_ms, idle_mw, avg_runs=50):
    """Run trtexec + synchronized tegrastats for a single engine."""
    if not os.path.isfile(engine_path):
        raise FileNotFoundError("Engine not found: {}".format(engine_path))

    size_mb = os.path.getsize(engine_path) / (1024.0 * 1024.0)
    print(
        "\n[Bench] {} ({}, {:.2f} MB) | warmup={}ms, duration={}s".format(
            name, engine_path, size_mb, warmup_ms, duration_s
        )
    )

    fd, pwr_log = tempfile.mkstemp(prefix="tegra_pwr_", suffix=".log")
    os.close(fd)
    cmd = [
        trtexec_path,
        "--loadEngine={}".format(engine_path),
        "--warmUp={}".format(warmup_ms),
        "--duration={}".format(duration_s),
        "--avgRuns={}".format(avg_runs),
    ]

    ts_proc = start_tegrastats(interval_ms, pwr_log)
    try:
        rc, out = run_cmd(cmd)
    finally:
        stop_tegrastats(ts_proc)

    pwr_text = read_text_file(pwr_log)
    try:
        os.remove(pwr_log)
    except Exception:
        pass

    if rc != 0:
        print(out[-2000:])
        raise RuntimeError("trtexec failed for {} (exit code {})".format(name, rc))

    lat = parse_trtexec_output(out)
    if lat["gpu_median_ms"] is None:
        print(out[-2000:])
        raise RuntimeError("Could not parse GPU median latency from trtexec output for {}".format(name))

    # Trim warmup ramp samples (+2s engine load/warmup margin) so power reflects steady-state load
    trim_head = max(5, int((warmup_ms + 1500) / float(interval_ms)))
    pwr = parse_tegrastats(pwr_text, trim_head=trim_head, trim_tail=2)

    gpu_med = lat["gpu_median_ms"]
    fps_gpu = 1000.0 / gpu_med
    fps_host = (1000.0 / lat["host_median_ms"]) if lat["host_median_ms"] else fps_gpu
    energy_total_mj = pwr["power_avg_mw"] * (gpu_med / 1000.0)
    dyn_mw = max(0.0, pwr["power_avg_mw"] - idle_mw)
    energy_dyn_mj = dyn_mw * (gpu_med / 1000.0)

    record = {
        "name": name,
        "engine_path": os.path.abspath(engine_path),
        "engine_size_mb": round(size_mb, 2),
        "gpu_median_ms": round(gpu_med, 3),
        "gpu_mean_ms": round(lat["gpu_mean_ms"], 3) if lat["gpu_mean_ms"] is not None else None,
        "gpu_p99_ms": round(lat["gpu_p99_ms"], 3) if lat["gpu_p99_ms"] is not None else None,
        "host_median_ms": round(lat["host_median_ms"], 3) if lat["host_median_ms"] is not None else None,
        "e2e_median_ms": round(lat["e2e_median_ms"], 3) if lat["e2e_median_ms"] is not None else None,
        "fps_gpu_median": round(fps_gpu, 2),
        "fps_host_median": round(fps_host, 2),
        "power_rail": pwr["power_rail"],
        "power_samples": pwr["num_samples"],
        "power_avg_mw": pwr["power_avg_mw"],
        "power_avg_w": pwr["power_avg_w"],
        "power_dynamic_w": round(dyn_mw / 1000.0, 3),
        "energy_total_mj_per_frame": round(energy_total_mj, 1),
        "energy_dynamic_mj_per_frame": round(energy_dyn_mj, 1),
        "gpu_temp_avg_c": pwr["gpu_temp_avg_c"],
        "gpu_temp_max_c": pwr["gpu_temp_max_c"],
        "ram_avg_mb": pwr["ram_avg_mb"],
    }

    print(
        "[Result] {} | Size={:.2f} MB | GPU={:.2f} ms ({:.2f} FPS) | "
        "Power={:.2f} W (n={}) | Energy={:.1f} mJ/fr (dyn {:.1f} mJ/fr) | Temp={:.1f} C".format(
            name,
            record["engine_size_mb"],
            record["gpu_median_ms"],
            record["fps_gpu_median"],
            record["power_avg_w"],
            record["power_samples"],
            record["energy_total_mj_per_frame"],
            record["energy_dynamic_mj_per_frame"],
            record["gpu_temp_avg_c"],
        )
    )
    return record


def parse_named_items(items):
    """Parse ['Name=path', 'path2'] into list of (name, path) tuples."""
    parsed = []
    for item in items:
        if "=" in item:
            name, path = item.split("=", 1)
            parsed.append((name.strip(), os.path.expanduser(path.strip())))
        else:
            path = os.path.expanduser(item.strip())
            name = os.path.splitext(os.path.basename(path))[0]
            parsed.append((name, path))
    return parsed


def print_markdown_table(results, sys_info, idle_stats):
    print("\n" + "=" * 96)
    print("JETSON TENSORRT BENCHMARK SUMMARY")
    print("Device: {} | TRT: {} | Mode: {}".format(
        sys_info["device_model"], sys_info["tensorrt_version"], sys_info["nvpmodel"]
    ))
    print("Idle Baseline: {:.2f} W ({}, n={}) | GPU Temp: {:.1f} C".format(
        idle_stats["power_avg_w"], idle_stats["power_rail"], idle_stats["num_samples"], idle_stats["gpu_temp_avg_c"]
    ))
    print("=" * 96)
    header = (
        "| Model | Engine (MB) | GPU Med (ms) | Host Med (ms) | FPS (GPU) | "
        "Power (W) | Energy (mJ/fr) | Dyn (mJ/fr) | GPU Temp (C) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    print(header)
    print(sep)
    for r in results:
        host_str = "{:.2f}".format(r["host_median_ms"]) if r["host_median_ms"] is not None else "-"
        print(
            "| {name} | {sz:.2f} | {gmed:.2f} | {hmed} | {fps:.2f} | "
            "{pw:.2f} | {etot:.1f} | {edyn:.1f} | {tmp:.1f} |".format(
                name=r["name"],
                sz=r["engine_size_mb"],
                gmed=r["gpu_median_ms"],
                hmed=host_str,
                fps=r["fps_gpu_median"],
                pw=r["power_avg_w"],
                etot=r["energy_total_mj_per_frame"],
                edyn=r["energy_dynamic_mj_per_frame"],
                tmp=r["gpu_temp_avg_c"],
            )
        )
    print("=" * 96)


def main():
    parser = argparse.ArgumentParser(
        description="Standardized Jetson TensorRT benchmark (latency, FPS, power, mJ/frame)."
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        default=[],
        help="List of engines as Name=path.engine (or path.engine).",
    )
    parser.add_argument(
        "--onnx",
        nargs="+",
        default=[],
        help="Optional ONNX files as Name=path.onnx to build FP16 engines before benchmarking.",
    )
    parser.add_argument("--trtexec", default=DEFAULT_TRTEXEC, help="Path to trtexec binary.")
    parser.add_argument("--fp32", action="store_true", help="Build FP32 instead of FP16 when using --onnx.")
    parser.add_argument("--workspace-mb", type=int, default=512, help="TRT workspace in MB (default: 512).")
    parser.add_argument("--warmup-ms", type=int, default=5000, help="trtexec warmup in ms (default: 5000).")
    parser.add_argument("--duration", type=int, default=30, help="trtexec benchmark duration in seconds (default: 30).")
    parser.add_argument("--idle-duration", type=int, default=10, help="Idle power measurement in seconds (default: 10).")
    parser.add_argument("--cooldown", type=int, default=10, help="Cooldown between models in seconds (default: 10).")
    parser.add_argument("--interval-ms", type=int, default=100, help="tegrastats sampling interval in ms (default: 100).")
    parser.add_argument("--avg-runs", type=int, default=50, help="trtexec --avgRuns window (default: 50).")
    parser.add_argument("--output", default="jetson_trt_benchmark.json", help="Output JSON report path.")
    args = parser.parse_args()

    if not args.engines and not args.onnx:
        parser.error("Provide at least one --engines or --onnx argument.")

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        print(
            "[Warning] Not running as root. On JetPack 4.5, tegrastats may fail to read power rails "
            "(POM_5V_IN). Recommended: run with `sudo python3 ...`."
        )

    sys_info = get_system_info(args.trtexec)
    trt_major = get_trt_major_version(sys_info["tensorrt_version"])
    print("[System] Device: {}".format(sys_info["device_model"]))
    print("[System] L4T:    {}".format(sys_info["l4t_release"]))
    print("[System] Mode:   {}".format(sys_info["nvpmodel"]))
    print("[System] TRT:    {} (major={})".format(sys_info["tensorrt_version"], trt_major))

    targets = parse_named_items(args.engines)

    # Build any ONNX models first
    for name, onnx_path in parse_named_items(args.onnx):
        prec = "fp32" if args.fp32 else "fp16"
        eng_path = os.path.splitext(onnx_path)[0] + "_{}.engine".format(prec)
        build_engine_from_onnx(
            args.trtexec, onnx_path, eng_path, fp16=(not args.fp32),
            workspace_mb=args.workspace_mb, trt_major=trt_major,
        )
        targets.append((name, eng_path))

    idle_stats = measure_idle(args.idle_duration, args.interval_ms)

    results = []
    for idx, (name, eng_path) in enumerate(targets):
        if idx > 0 and args.cooldown > 0:
            print("\n[Cooldown] Sleeping {}s to stabilize thermals...".format(args.cooldown))
            time.sleep(args.cooldown)
        rec = benchmark_engine(
            name=name,
            engine_path=eng_path,
            trtexec_path=args.trtexec,
            warmup_ms=args.warmup_ms,
            duration_s=args.duration,
            interval_ms=args.interval_ms,
            idle_mw=idle_stats["power_avg_mw"],
            avg_runs=args.avg_runs,
        )
        results.append(rec)

    print_markdown_table(results, sys_info, idle_stats)

    report = {
        "system": sys_info,
        "protocol": {
            "warmup_ms": args.warmup_ms,
            "duration_s": args.duration,
            "idle_duration_s": args.idle_duration,
            "cooldown_s": args.cooldown,
            "interval_ms": args.interval_ms,
            "avg_runs": args.avg_runs,
        },
        "idle": idle_stats,
        "results": results,
    }
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print("\n[Saved] Full benchmark report -> {}".format(os.path.abspath(args.output)))


if __name__ == "__main__":
    main()
