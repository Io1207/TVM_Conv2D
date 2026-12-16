"""Result tables shared by run.py (CPU) and gpu.py (GPU)."""

from .harness import benchmark, build, verify


class Table:
    def __init__(self, title, ref_name=None, extra_col=None):
        self.title, self.ref_name, self.extra_col, self.rows = title, ref_name, extra_col, []

    def add(self, name, ms, gflops, pct, extra=""):
        self.rows.append((name, ms, gflops, pct, extra))

    def markdown(self):
        ref = next((r[1] for r in self.rows if r[0] == self.ref_name), None)
        head = "| Variant | Time (ms) | GFLOP/s | % of peak |"
        sep = "|---|---:|---:|---:|"
        if ref:
            head, sep = head + f" vs {self.ref_name} |", sep + "---:|"
        if self.extra_col:
            head, sep = head + f" {self.extra_col} |", sep + "---:|"
        out = [f"### {self.title}", "", head, sep]
        for name, ms, gf, pct, extra in self.rows:
            line = f"| {name} | {ms:.3f} | {gf:.1f} | {pct:.1f}% |"
            if ref:
                line += f" {ref / ms:.2f}× |"
            if self.extra_col:
                line += f" {extra} |"
            out.append(line)
        return "\n".join(out)


def run_table(title, variants, s, target, peak, bias_relu=False, ref_name=None,
              extra=None, extra_col=None, dev=None, skip_errors=False):
    """Build, verify and time every variant; returns a Table."""
    print(f"\n== {title}")
    tab = Table(title, ref_name, extra_col)
    for name, v in variants.items():
        try:
            lib = build(v, target)
            verify(lib, s, bias_relu=bias_relu, dev=dev)
            r = benchmark(lib, s, name, bias_relu=bias_relu, peak_gflops=peak.gflops, dev=dev)
        except Exception as e:  # noqa: BLE001
            if not skip_errors:
                raise
            print(f"[skip] {name}: {type(e).__name__}: {str(e).splitlines()[-1][:120]}")
            continue
        print(r)
        tab.add(name, r.median_ms, r.gflops, r.pct_peak, (extra or {}).get(name, ""))
    return tab
