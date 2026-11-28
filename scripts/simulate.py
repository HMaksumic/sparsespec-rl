#!/usr/bin/env python3
"""End-to-end offline pipeline on the synthetic model: profile -> calibrate -> tune (C)
-> evaluate A-E plus ablations. It writes the same artifacts the GPU pipeline will
write: profiling CSV, headroom JSON, per-config traces and a summary JSON.

SYNTHETIC NUMBERS ARE FOR PIPELINE DEVELOPMENT ONLY. NEVER PUT THEM ON THE POSTER.

    python scripts/simulate.py --quick
    python scripts/simulate.py --eval-alpha-scale 0.9   # later checkpoint drafts worse
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsespec_rl.analysis import headroom, oracle_table, trajectory_weights  # noqa: E402
from sparsespec_rl.binning import LogBins, StateBins  # noqa: E402
from sparsespec_rl.controller import (  # noqa: E402
    AdaptiveConfig,
    AdaptiveController,
    FixedController,
    LatencyModel,
    OracleController,
    TauPrior,
)
from sparsespec_rl.driver import RolloutLog, run_rollout  # noqa: E402
from sparsespec_rl.records import ProfileRecord, write_records  # noqa: E402
from sparsespec_rl.results import run_metadata, write_json  # noqa: E402
from sparsespec_rl.sim import ModelOracle, SimulatedEngine, SyntheticModel, sample_requests  # noqa: E402
from sparsespec_rl.types import DENSE, budget_label  # noqa: E402

BUDGETS = (0.03, 0.05, 0.10)  # s=0.20 dropped: docs/decisions/2026-11-27-drop-s020.md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--max-output", type=int, default=8192)
    ap.add_argument("--decision-interval", type=int, default=1)
    ap.add_argument("--timing-noise", type=float, default=0.03)
    ap.add_argument("--eval-alpha-scale", type=float, default=1.0, help="<1: eval checkpoint drafts worse than profiled one")
    ap.add_argument("--oracle-bins-per-octave", type=int, default=1, help="(B, M) bin resolution for oracle/headroom")
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    args = ap.parse_args()
    if args.quick:
        args.prompts, args.group, args.concurrency, args.max_output = 8, 4, 32, 2048
    out = args.out or Path("results/scratch/sim") / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    calib_model = SyntheticModel()
    eval_model = SyntheticModel(alpha_scale=args.eval_alpha_scale)
    sets = {
        name: sample_requests(args.prompts, args.group, args.seed * 10 + i, max_output=args.max_output)
        for i, name in enumerate(("profile", "validation", "eval"), start=1)
    }

    def run(name, controller, requests, model, seed) -> RolloutLog:
        engine = SimulatedEngine(
            requests, model, max_concurrency=args.concurrency, seed=seed, timing_noise=args.timing_noise
        )
        log = run_rollout(engine, controller, decision_interval=args.decision_interval)
        assert log.committed_tokens == engine.total_output_tokens, "simulator lost tokens"
        print(f"  {name:<28} {log.throughput_tok_s:10.1f} tok/s  rounds={len(log.rounds)}", flush=True)
        return log

    # 1. Profiling: fixed budgets + dense, at two concurrency levels so B and M decorrelate.
    print("profiling (calibration checkpoint)")
    records: list[ProfileRecord] = []
    for conc in sorted({args.concurrency, max(1, args.concurrency // 4)}):
        for b in (*BUDGETS, DENSE):
            eng = SimulatedEngine(sets["profile"], calib_model, max_concurrency=conc, seed=args.seed + 1, timing_noise=args.timing_noise)
            log = run_rollout(eng, FixedController(b))
            run_id = f"profile-{budget_label(b)}-c{conc}"
            records += [ProfileRecord(run_id, "synthetic-calib", args.seed + 1, r) for r in log.rounds]
    write_records(out / "profile_rounds.csv", records)
    calib_rounds = [r.result for r in records]

    # Oracle data must be independent of eval and come from the eval checkpoint.
    if args.eval_alpha_scale == 1.0:
        oracle_rounds = calib_rounds
    else:
        print("profiling (eval checkpoint, for the oracle only)")
        oracle_rounds = []
        for b in (*BUDGETS, DENSE):
            eng = SimulatedEngine(sets["profile"], eval_model, max_concurrency=args.concurrency, seed=args.seed + 1, timing_noise=args.timing_noise)
            oracle_rounds += run_rollout(eng, FixedController(b)).rounds

    bins = StateBins(LogBins(args.oracle_bins_per_octave), LogBins(args.oracle_bins_per_octave))
    latency_fit = LatencyModel.from_results(calib_rounds, k=calib_model.k)
    tau_prior = TauPrior.from_results(calib_rounds)
    table = oracle_table(oracle_rounds, bins)

    # 2. Validation: tune the fixed budget (C) on held-out prompts.
    print("validation (tuning C)")
    val = {b: run(f"val {budget_label(b)}", FixedController(b), sets["validation"], eval_model, args.seed + 2) for b in (*BUDGETS, DENSE)}
    best_s = max(BUDGETS, key=lambda b: val[b].throughput_tok_s)
    hr = headroom(calib_rounds, bins, weights=trajectory_weights(val[DENSE].rounds, bins))
    write_json(out / "headroom.json", hr, run_metadata(seed=args.seed, checkpoint_id="synthetic-calib", config=vars(args)))

    # 3. Evaluation on a third prompt set. Fresh calibrated model per adaptive run.
    def adaptive(cfg: AdaptiveConfig) -> AdaptiveController:
        lm = LatencyModel(latency_fit.draft_step, latency_fit.verify, latency_fit.dense_step)
        return AdaptiveController(lm, cfg, tau_prior=tau_prior)

    base = AdaptiveConfig(
        budgets=BUDGETS,
        decision_interval=args.decision_interval,
        switch_overhead_s=calib_model.switch_s,
        num_min_budget=calib_model.num_min_budget,
    )
    configs = {
        "A_dense": FixedController(DENSE),
        "B_fixed_0.05": FixedController(0.05),
        f"C_best_fixed_{best_s:g}": FixedController(best_s),
        "D_adaptive": adaptive(base),
        "E_oracle": OracleController(table, bins),
        "Estar_model_oracle_sim_only": ModelOracle(eval_model, BUDGETS),
        "ablation_adaptive_no_fallback": adaptive(AdaptiveConfig(**{**asdict(base), "allow_dense": False})),
        f"ablation_fixed_{best_s:g}_with_fallback": adaptive(AdaptiveConfig(**{**asdict(base), "budgets": (best_s,)})),
    }
    print("evaluation")
    logs = {name: run(name, c, sets["eval"], eval_model, args.seed + 3) for name, c in configs.items()}

    traces = out / "traces"
    traces.mkdir(exist_ok=True)
    for name, log in logs.items():
        with (traces / f"{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["round_index", "clock_s", "batch_size", "kv_tokens", "budget", "committed_tokens", "wall_s"])
            clock = 0.0
            for r in log.rounds:
                clock += r.wall_s
                w.writerow([r.round_index, f"{clock:.6f}", r.batch_size, r.kv_tokens, budget_label(r.budget), r.committed_tokens, f"{r.wall_s:.6g}"])

    t = {name: log.wall_s for name, log in logs.items()}
    c_name = f"C_best_fixed_{best_s:g}"
    tc, td, te = t[c_name], t["D_adaptive"], t["E_oracle"]
    oracle_gap = (tc - te) / tc
    summary = {
        "WARNING": "synthetic model, for pipeline development only",
        "best_fixed_s": best_s,
        "validation_throughput": {budget_label(b): l.throughput_tok_s for b, l in val.items()},
        "configs": {name: log.summary() for name, log in logs.items()},
        "speedup_vs_dense": {name: t["A_dense"] / v for name, v in t.items()},
        "D_vs_C_speedup": tc / td,
        # C excludes dense; when dense wins, D-vs-C flatters D. Always report this too.
        "D_vs_best_fixed_incl_dense_speedup": min(tc, t["A_dense"]) / td,
        "oracle_gap_vs_C": oracle_gap,
        # E is a binned lookup table, not a true upper bound: this can exceed 1.
        "headroom_recovered": (tc - td) / (tc - te) if oracle_gap > 0.01 else None,
        "D_vs_model_oracle_sim_only": t["Estar_model_oracle_sim_only"] / td,
    }
    path = write_json(out / "summary.json", summary, run_metadata(seed=args.seed, checkpoint_id="synthetic-eval", config=vars(args)))
    print(json.dumps({k: summary[k] for k in ("best_fixed_s", "D_vs_C_speedup", "D_vs_best_fixed_incl_dense_speedup", "oracle_gap_vs_C", "headroom_recovered", "D_vs_model_oracle_sim_only")}, indent=2))
    print(f"headroom (profiling table, trajectory-weighted): oracle gain vs best fixed sparse = "
          f"{hr['oracle_gain_vs_best_fixed_sparse']:.3f}, vs best fixed incl. dense = {hr['oracle_gain_vs_best_fixed_any']:.3f}")
    print(f"wrote {path.parent}")


if __name__ == "__main__":
    main()
