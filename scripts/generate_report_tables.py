"""Generate ready-to-paste Markdown & LaTeX tables from saved experiment JSONs."""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def format_2d_tables(metrics_path: str) -> None:
    if not os.path.isfile(metrics_path):
        print(f"[2D] Not found: {metrics_path}")
        return
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    m = data["metrics"]
    nfes = data["config"]["low_nfe_budgets"] + [200]
    labels = [("sm_dif", "SM-Dif"), ("fm_dif", "FM-Dif"), ("fm_ot", "FM-OT")]

    print("\n=== 2D Checkerboard (Markdown) ===")
    header = "| Method | " + " | ".join([f"NFE={n} Hit% / TV" for n in nfes]) + " |"
    sep = "| --- | " + " | ".join(["---"] * len(nfes)) + " |"
    print(header)
    print(sep)
    for k, name in labels:
        cols = []
        for n in nfes:
            entry = m[k][f"nfe_{n}"]
            cols.append(f"{entry['hit_rate']*100:.2f}% / {entry['tv_distance_to_uniform']:.4f}")
        print(f"| {name} | " + " | ".join(cols) + " |")

    print("\n=== 2D Checkerboard (LaTeX booktabs) ===")
    print("\\begin{tabular}{l" + "c" * len(nfes) + "}")
    print("\\toprule")
    print("方法 & " + " & ".join([f"NFE={n}" for n in nfes]) + " \\\\")
    print("\\midrule")
    for k, name in labels:
        cols = [f"{m[k][f'nfe_{n}']['hit_rate']*100:.2f}\\%" for n in nfes]
        print(f"{name} & " + " & ".join(cols) + " \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")


def format_cifar10_tables(out_root: str) -> None:
    print("\n=== CIFAR-10 Table 1 (DOPRI5) ===")
    for p in ("fm_dif", "fm_ot"):
        fp = os.path.join(out_root, p, "eval_dopri5", f"dopri5_eval_{p}.json")
        if os.path.isfile(fp):
            with open(fp, "r", encoding="utf-8") as f:
                d = json.load(f)
            print(
                f"  {p.upper():6s} | step={d['train_step']} | FID={d['fid']} ({d['fid_backend']}) | "
                f"NFE={d['avg_nfe']:.2f} (acc={d['avg_accepted_steps']:.1f}, rej={d['avg_rejected_steps']:.1f}) | "
                f"{d['ms_per_image']:.2f} ms/img"
            )
        else:
            print(f"  {p.upper():6s} | pending ({fp})")

    bench_fp = os.path.join(out_root, "solver_benchmark", "solver_benchmark.json")
    if os.path.isfile(bench_fp):
        with open(bench_fp, "r", encoding="utf-8") as f:
            b = json.load(f)
        print("\n=== CIFAR-10 Extra Task (Fixed-step Solvers) ===")
        for p in ("fm_ot", "fm_dif"):
            if p not in b["results"]:
                continue
            for solver, entries in b["results"][p].items():
                vals = " | ".join(
                    [f"NFE={e['nfe']}: FID={e['fid']:.2f} ({e['ms_per_image']:.1f}ms)" for e in entries if e["fid"] is not None]
                )
                print(f"  {p.upper():6s} - {solver:8s} | {vals}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toy2d_metrics", default=os.path.join(ROOT, "outputs", "toy2d", "metrics.json"))
    parser.add_argument("--cifar_root", default=os.path.join(ROOT, "outputs", "cifar10"))
    args = parser.parse_args()
    format_2d_tables(args.toy2d_metrics)
    format_cifar10_tables(args.cifar_root)


if __name__ == "__main__":
    main()
