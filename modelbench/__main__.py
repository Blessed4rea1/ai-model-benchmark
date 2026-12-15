"""modelbench CLI.

    python -m modelbench run  --out results/run.json --report results/REPORT.md
    python -m modelbench run  --datasets iris digits --models logreg mlp
    python -m modelbench gate --current results/run.json --baseline results/baseline.json
"""
from __future__ import annotations

import argparse
import os
import sys

from . import runner
from .adapters import default_zoo
from .report import to_markdown


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="modelbench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--datasets", nargs="+", default=runner.DATASETS)
    r.add_argument("--models", nargs="+")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="results/run.json")
    r.add_argument("--report", default="results/REPORT.md")
    g = sub.add_parser("gate")
    g.add_argument("--current", required=True)
    g.add_argument("--baseline", required=True)
    g.add_argument("--max-acc-drop", type=float, default=0.02)
    g.add_argument("--max-latency-ratio", type=float, default=1.5,
                   help="raise on shared CI runners whose timings are noisy")
    a = p.parse_args(argv)

    if a.cmd == "run":
        zoo = default_zoo(a.seed)
        models = {k: zoo[k] for k in a.models} if a.models else zoo
        run = runner.run_suite(models, a.datasets, a.seed)
        for path in (a.out, a.report):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        runner.save(run, a.out)
        md = to_markdown(run)
        open(a.report, "w").write(md)
        print(md)
        return 0
    problems = runner.regression_gate(runner.load(a.current), runner.load(a.baseline),
                                       a.max_acc_drop, a.max_latency_ratio)
    for pr in problems:
        print("REGRESSION:", pr)
    print("gate:", "FAIL" if problems else "PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
