"""
  Usage:
    python summarize_cpu.py # all runs
    python summarize_cpu.py --cpu apple-m3  # only one CPU

  For each (CPU, thread count, layer) it compares the register tiles,
  picks the fastest, and reports from that run: the headline ratios, the
  ablation sorted by impact, and the fusion speedup with the effective bandwidth
  of the unfused epilogue
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def hand_row(run):
    """The fully scheduled hand-written variant for this run's tile."""
    rows = {r["variant"]: r for r in run["tables"]["steps"]}
    tiled = [v for v in rows if v.startswith("4 + parallel (kt=")]
    return rows[tiled[0]] if tiled else rows["4 + parallel"]

def row(run, table, name):
    for r in run["tables"].get(table, []):
        if r["variant"].startswith(name):
            return r
    return None

def fmt_x(a, b):
    if not (a and b):
        return "n/a"
    x = a / b
    return f"{x:.0f}×" if x >= 10 else f"{x:.2f}x"

def summarise(runs):
    out = []
    first = runs[0]
    out.append(f"## {first['cpu']}, {first['threads']} threads, layer {first['shape']}")
    out.append(f"{first['mflop']:.0f} MFLOP, arithmetic intensity {first['intensity_flop_per_byte']:.0f} FLOP/B"
        f"Peak model: {first['peak_gflops']:.0f} GFLOP/s ({first['peak_how']}).")
    out.append("")

    out.append("### Register tile (kt x vec)")
    out.append("| kt | vec | GFLOP/s | % peak | run |")
    out.append("|---:|---:|---:|---:|---|")
    by_tile = sorted(runs, key=lambda r: -hand_row(r)["gflops"])
    for r in by_tile:
        h = hand_row(r)
        out.append(f"| {r['kt']} | {r['vec']} | {h['gflops']:.1f} | {h['pct_peak']:.1f}% | {r['timestamp']} |")
    best = by_tile[0]
    out.append(f"\nBest tile: **kt={best['kt']}, vec={best['vec']}**. Everything below uses that run.\n")

    # headline
    h = hand_row(best)
    naive = row(best, "steps", "naive")
    blas = row(best, "steps", "im2col + BLAS")
    msch = row(best, "steps", "MetaSchedule")
    out.append("### Headline")
    out.append("| | GFLOP/s | % peak | hand schedule is |")
    out.append("|---|---:|---:|---:|")
    out.append(f"| hand schedule | {h['gflops']:.1f} | {h['pct_peak']:.1f}% | |")
    for name, r in (("naive", naive), ("im2col + BLAS", blas), ("MetaSchedule", msch)):
        if r:
            out.append(f"| {name} | {r['gflops']:.1f} | {r['pct_peak']:.1f}% | {fmt_x(h['gflops'], r['gflops'])} faster |")
    out.append("")

    out.append("### Cumulative steps")
    out.append("| step | GFLOP/s | gain over previous |")
    out.append("|---|---:|---:|")
    prev = None
    for r in best["tables"]["steps"]:
        if r["variant"][0].isdigit() or r["variant"] == "naive":
            gain = fmt_x(r["gflops"], prev) if prev else ""
            out.append(f"| {r['variant']} | {r['gflops']:.1f} | {gain} |")
            prev = r["gflops"]
    out.append("")

    # ablation (from the best-tile run that has one; else any run)
    abl_run = next((r for r in by_tile if "ablation" in r["tables"]), None)
    if abl_run:
        rows = abl_run["tables"]["ablation"]
        full = next(r for r in rows if r["variant"] == "full schedule")
        out.append(f"### Ablation (kt={abl_run['kt']}, vec={abl_run['vec']}): slowdown when one primitive is removed")
        out.append("| removed | GFLOP/s | slowdown |")
        out.append("|---|---:|---:|")
        for r in sorted((r for r in rows if r is not full), key=lambda r: r["gflops"]):
            out.append(f"| {r['variant'].lstrip('- ')} | {r['gflops']:.1f} | {full['ms'] and r['ms'] / full['ms']:.2f}× |")
        out.append("")

    # fusion
    fus_run = next((r for r in by_tile if "fusion" in r["tables"]), None)
    if fus_run:
        unf = row(fus_run, "fusion", "conv+bias+relu unfused")
        fus = row(fus_run, "fusion", "conv+bias+relu fused")
        saved = unf["ms"] - fus["ms"]
        extra = fus_run["fusion_extra_bytes"]
        speedup = unf["ms"] / fus["ms"]
        # trim <5% diff since might be due to noise, shouldn't use for bandwidth computatuion
        bw = extra / (saved * 1e-3) / 1e9 if speedup >= 1.05 else None
        out.append(f"### Fusion (kt={fus_run['kt']}, vec={fus_run['vec']})")
        out.append(f"Fused {fus['ms']:.3f} ms vs unfused {unf['ms']:.3f} ms: **{unf['ms'] / fus['ms']:.2f}×**. "
            f"Unfused moves {extra / 2**20:.1f} MiB more"
            + (f"; the saved time implies an effective **{bw:.0f} GB/s** for the unfused epilogue." if bw
               else "; the difference is within noise (< 5%): at this size the extra traffic stays in cache."))
        out.append("")

    out.append(f"- Hand schedule: **{h['gflops']:.0f} GFLOP/s ({h['pct_peak']:.0f}% of peak)**, "
        f"**{fmt_x(h['gflops'], naive['gflops'])}** over naive"
        + (f", **{fmt_x(h['gflops'], blas['gflops'])}** vs im2col + BLAS" if blas else "")
        + (f", **{100 * h['gflops'] / msch['gflops']:.0f}%** of MetaSchedule" if msch else "") + ".")
    if abl_run:
        top = sorted((r for r in rows if r is not full), key=lambda r: r["gflops"])[:3]
        out.append("- Biggest primitives: " + ", ".join(f"{r['variant'].lstrip('- ')} {r['ms'] / full['ms']:.1f}x"
                                                 for r in top) + ".")
    if fus_run:
        out.append(f"- Fusion: {speedup:.2f}x on this layer"
            + (f" (unfused epilogue at ~{bw:.0f} GB/s)." if bw else " (within noise; use a larger layer)."))
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", help="only runs whose CPU name starts with this")
    a = ap.parse_args()

    runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("cpu_*.json"))]
    if a.cpu:
        runs = [r for r in runs if r["cpu"].startswith(a.cpu)]
    if not runs:
        raise SystemExit("no results/cpu_*.json yet: run `python run.py --all` first")

    groups = defaultdict(list)
    for r in runs:
        groups[(r["cpu"], r["threads"], r["shape"])].append(r)

    lines = ["# CPU results summary", ""]
    for key in sorted(groups):
        lines += summarise(groups[key])
    text = "\n".join(lines)
    print(text)
    (RESULTS / "cpu_summary.md").write_text(text + "\n")
    print(f"(written to {RESULTS / 'cpu_summary.md'})")


if __name__ == "__main__":
    main()