"""Komut satiri: tum sonuclari tek komutla uretir.

Ornek:
    python -I -m sepsis6h.pipeline --stages all
    python -I -m sepsis6h.pipeline --stages eda tune main
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from . import controls, eda, experiments as ex, plots, robustness, summarize
from .config import load_config, path

STAGES = ["prepare", "eda", "tune", "main", "update", "ablation", "subgroups", "shift", "errors", "controls",
          "dca", "transport", "repeat", "repeat_ablation", "figures"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--stages", nargs="+", default=["all"], choices=STAGES + ["all"])
    ap.add_argument("--ablations", nargs="*", default=None, help="yalnizca bu ablation'lari calistir")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    stages = STAGES if "all" in a.stages else a.stages
    cfg = load_config(a.config)
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if a.threads:
        torch.set_num_threads(a.threads)

    t00 = time.time()
    ctx = ex.Context(cfg)
    res = ctx.res
    tuned = json.loads((res / "tuning.json").read_text()) if (res / "tuning.json").exists() else None
    for st in stages:
        t0 = time.time()
        print(f"\n===== {st} =====")
        if st == "prepare":
            print(f"saatlik tablo: {ctx.hourly.shape}, hasta: {len(ctx.summary)}")
        elif st == "eda":
            d, flow = ctx.data()
            ex.save_table(ctx, flow, "cohort_flow")
            ex.save_table(ctx, eda.data_checks(ctx.hourly, ctx.summary), "eda_data_checks")
            ex.save_table(ctx, eda.table1(d.meta, d.tab), "eda_table1")
            ex.save_table(ctx, eda.window_quality(d.X, d.meta), "eda_window_quality")
            print(flow.to_string(index=False))
            print(eda.data_checks(ctx.hourly, ctx.summary).T.to_string())
        elif st == "tune":
            tuned = ex.stage_tune(ctx)
        elif st == "main":
            ex.stage_main(ctx, tuned)
        elif st == "update":
            ex.stage_update(ctx, tuned)
        elif st == "ablation":
            ex.stage_ablation(ctx, tuned, a.ablations)
            ex.stage_ablation_paired(ctx)
        elif st == "subgroups":
            ex.stage_subgroups(ctx)
        elif st == "shift":
            ex.stage_shift(ctx, tuned)
        elif st == "errors":
            ex.stage_errors(ctx)
        elif st == "controls":
            controls.stage_controls(ctx, tuned)
        elif st == "dca":
            robustness.stage_dca(ctx)
        elif st == "transport":
            robustness.stage_transport(ctx)
        elif st == "repeat":
            robustness.stage_repeat(ctx, tuned)
        elif st == "repeat_ablation":
            robustness.stage_repeat_ablation(ctx)
        elif st == "figures":
            plots.all_figures(res)
            summarize.write_all()
        print(f"----- {st}: {time.time() - t0:.0f} sn")
    print(f"\nToplam: {(time.time() - t00) / 60:.1f} dk")


if __name__ == "__main__":
    main()
