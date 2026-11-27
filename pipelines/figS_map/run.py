#!/usr/bin/env python3
"""Driver for the two analytic supplementary figures: supp_manyR_regime_map and critical_variance.

Both figures are closed-form (no simulations), so --fast and --full are identical.
Run from the repository root:  python pipelines/figS_map/run.py [--fast | --full]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILDERS = ["analysis/build_supp_manyR_regime_map.py", "analysis/figS_critical_variance.py"]
OUTPUTS = ["figures/supp_manyR_regime_map", "figures/critical_variance"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true", help="default; identical to --full (analytic figures)")
    g.add_argument("--full", action="store_true", help="identical to --fast (analytic figures)")
    ap.parse_args()
    for b in BUILDERS:
        subprocess.run([sys.executable, str(ROOT / b)], cwd=ROOT, check=True)
    for o in OUTPUTS:
        for ext in ("pdf", "png"):
            assert (ROOT / f"{o}.{ext}").exists(), f"missing {o}.{ext}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
