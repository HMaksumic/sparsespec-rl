# opt_8b results: score sharing on Qwen3-8B (predictions §5, §9)

Run: `results/opt_8b/20261213-0023`. Qwen3-8B (36 layers), same workload and settings as opt_final (64 DAPO
problems × 8, batch 256, 16K, temperature 1), 3 blocks of dense / base / s2 / s4, plus overlap and kernel probes.
The arms are score sharing alone on stock SparseSpec: s2 = groups of 2 (19 scoring layers), s4 = groups of 4 (11).
The protocol of §5 (P5.3) was followed: the prediction (+9.5%, §9, commit cf4363c) was committed before any
sharing throughput was read.

## Throughput

| | base | s2 | s4 | dense |
|---|---|---|---|---|
| Tokens/s, mean of 3 | 4,365 | 4,549 | 4,830 | 3,477 |
| Acceptance | 82.8% | 80.9% | 81.3% | — |

s4 vs base, same block: +9.2%, +11.5% and +11.3%, mean **+10.7%**. s2: +4.6%, +6.7% and +1.4%, mean +4.2%.
Only block 2 has base and s4 on one node (+11.5%). The two kernel-probe cells, both on node4300, give a second
same-node pair: +10.3% (probe overhead is the same in both). Stock SparseSpec vs SparseSpec's dense decoding:
1.26× (1.7B: 1.56×).

## Accuracy (paired by problem against base, 68.6%)

s2 −0.8 [−3.2, +1.5]; s4 −1.8 [−4.0, +0.6]; dense **−29.3 [−35.9, −23.0]**. The dense path's fault (see the
opt_final report) is larger on 8B.

## Against the predictions

- **P5.2 holds.** s4 > base and s2 > base in mean paired ratio.
- **P5.3 holds.** Predicted +9.5% (band +5.5 to +13.5), measured +10.7%. As expected qualitatively, the gain is
  smaller than on 1.7B, where sharing alone gave +13.3% (groups of 4).
- **P5.1, kernel costs.** 8B: score 0.83 + top-k 0.06 ns per scoring layer per KV token (b_kernel 0.88); attention
  36.95 ns per verify-KV token. The 1.7B values come from mech_probe.

Node pairing is weak (1 regular block + the probe pair), so `opt_8b_confirm` (§10) repeats base vs s4 in 4
single-node blocks on new problems.

## Replication: opt_8b_confirm (`results/opt_8b_confirm/20261213-0350`, predictions §10)

4 blocks of base + s4 on 64 new problems (prompt seed 1). Blocks 2–4 ran on one node. Block 1 was split by a
preemption (base on node4300, s4 on node4802) and is excluded from the paired analysis.

| | base | s4 |
|---|---|---|
| Tokens/s (mean of 4) | 4,055 | 4,530 |
| Acceptance | 81.8% | 80.4% |

- **P10.1 holds.** s4 vs base, paired, single-node blocks: **+11.4%** [+6.9, +16.2], faster in 3/3 (block 1:
  +12.6%). Inside P5.3's band (+5.5 to +13.5%).
- **P10.2 holds.** Accuracy s4 − base: +1.0 [−1.3, +3.2] (base 54.7% on these problems).

Over both 8B runs, sharing alone with groups of 4 gains +9.2% to +13.6% in all 7 blocks; the prediction was +9.5%.
