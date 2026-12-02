"""Turn measured cohort results into inputs for the existing adaptive controller.

The CLI orchestrates GPU experiments; this library serializes/reloads calibration
and summarizes trials. Training can load a profile without invoking the CLI.
"""

from dataclasses import asdict
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import statistics
from typing import Any

from .controller_integration import ControllerIntegration
from ..controller.adaptive import AdaptiveConfig, AdaptiveController
from ..controller.latency import LatencyModel, LinearCost
from ..controller.tau import TauPrior
from ..types import DENSE, RoundResult, is_dense


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summarize_request_timings(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Add per-call timing percentiles when building reports, keeping raw metrics."""
    summary = dict(metrics)
    for field in ('latency_s', 'ttft_s'):
        values = [r[field] for r in metrics.get('requests', []) if r.get(field) is not None]
        for label, fraction in (('p50', .50), ('p95', .95)):
            summary[field.removesuffix('_s') + f'_{label}_s'] = _percentile(values, fraction)
    return summary


def calibration(results, *, k, budgets, meta, cells):
    """Fit existing phase-cost/yield models and record their measurement provenance."""
    results = list(results)
    if not meta.get('gpus'):
        raise ValueError('GPU calibration requires hardware metadata')
    if not {DENSE, *budgets}.issubset({r.budget for r in results}):
        raise ValueError('profiling has no complete windows for one or more requested budgets')
    # Check the workload design, not exact KV lengths after generation: decoding
    # grows contexts, and different batches can finish at different lengths.
    # The fit below still consumes the actual measured KV lengths.
    contexts = {}
    for batch_size, context_tokens in cells:
        contexts.setdefault(batch_size, set()).add(context_tokens)
    if len(contexts) < 2 or len(set.intersection(*contexts.values())) < 2:
        raise ValueError('calibration must vary batch size and per-request context independently')
    # Reuse the controller owner's models and budget options; this adds measured
    # parameters, not another budget-selection algorithm.
    model = LatencyModel.from_results(results, k)
    prior = TauPrior.from_results(results)
    return dict(schema=1, kind='gpu_synchronized_cohort', k=k, budgets=list(budgets),
                num_min_budget=128, meta=meta,
                costs={name: asdict(getattr(model, name)) for name in ('draft_step', 'verify', 'dense_step')},
                tau=[dict(budget=s, context_bin=b, value=v) for (s, b), v in sorted(prior.table.items())])


def controller_from_profile(path, *, k=6, gpu_name=None):
    """Reconstruct the existing policy after checking profile compatibility."""
    profile = json.loads(Path(path).read_text())
    if profile.get('schema') != 1 or profile.get('kind') != 'gpu_synchronized_cohort':
        raise ValueError('controller requires a real GPU cohort calibration')
    if profile['k'] != k or profile['num_min_budget'] != 128:
        raise ValueError('controller profile has incompatible stride or KV floor')
    if gpu_name is not None and gpu_name not in [g['name'] for g in profile.get('meta', {}).get('gpus', [])]:
        raise ValueError('controller profile belongs to a different GPU type; recalibrate here')
    # Restore fitted coefficients and the per-budget/context yield prior. Native
    # hooks supply online acceptance feedback once generation begins.
    costs = {}
    for name in ('draft_step', 'verify', 'dense_step'):
        values = profile['costs'][name]
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError('profile costs must be finite and nonnegative')
        costs[name] = LinearCost(**values)
    prior = TauPrior({(r['budget'], r['context_bin']): r['value'] for r in profile['tau']})
    return AdaptiveController(LatencyModel(**costs),
                              AdaptiveConfig(budgets=tuple(profile['budgets']), k=k), prior)


def summarize_trials(rows):
    """Summarize measured warm calls; cold load/warmup remain in the raw reports."""
    groups = {}
    for row in rows:
        key = row['mode']
        groups.setdefault(key, []).append(row)
    result = {}
    for mode, trials in groups.items():
        elapsed = [r['metrics']['wall_s'] for r in trials]
        tokens = sum(r['metrics']['output_tokens'] for r in trials)
        # Ratio of sums weights by actual measured duration; averaging each
        # trial's tokens/s would give short trials disproportionate influence.
        result[mode] = dict(trials=len(trials), wall_median_s=statistics.median(elapsed),
                            wall_min_s=min(elapsed), wall_max_s=max(elapsed),
                            output_tok_s=tokens / sum(elapsed),
                            output_tokens=tokens, total_wall_s=sum(elapsed))
    return result


def profile_rows(metrics):
    """Convert only explicitly synchronized cohort measurements to controller rows."""
    if metrics.get('scheduling_mode') != 'synchronized_cohort':
        raise ValueError('mixed native events cannot be converted to calibration rounds')
    return [RoundResult(**r) for r in metrics['profile_rounds']]


class CohortProfiler:
    """Measure uniform synchronized batches for controller cost calibration."""
    def __init__(self, k: int) -> None:
        self.k = k
        self.rounds = []
        self._round = None

    def record_step(self, rows, read_kv, windows, phase, elapsed):
        """Only uniform, synchronous cohorts produce RoundResult calibration rows."""
        if phase == 'NORMAL' and all(row[5] for row in rows):
            # After prefill, a uniform NORMAL forward is one dense AR calibration
            # step, independent of how many steps the policy groups for feedback.
            if any(not is_dense(row[4]) for row in rows):
                raise RuntimeError('cohort NORMAL decode must be genuine dense AR')
            committed = sum(min(ControllerIntegration.committed_length(r), r.len_input + r.len_output) - start
                            for r, _, _, start, _, _ in rows)
            self.rounds.append(RoundResult(len(self.rounds), DENSE, len(rows),
                                          sum(row[2] for row in rows), committed,
                                          t_dense_s=elapsed, dense_steps=1))
        elif phase == 'DRAFT':
            # Accumulate all k forwards; a single draft forward is not a round.
            if self._round is None:
                self._round = dict(rows=rows, draft_s=0.0, read_kv=0, steps=0)
            acc = self._round
            acc['draft_s'] += elapsed
            acc['read_kv'] += read_kv
            acc['steps'] += 1
        elif phase == 'VERIFY':
            acc = self._round
            if acc is None or acc['steps'] != self.k:
                raise RuntimeError('incomplete cohort speculative window')
            start_rows = acc['rows']
            budgets = {row[4] for row in start_rows}
            if len(budgets) != 1:
                raise RuntimeError('calibration cohort used different budgets')
            committed = sum(min(ControllerIntegration.committed_length(r), r.len_input + r.len_output) - start
                            for r, _, _, start, _, _ in start_rows)
            latest = windows[-len(start_rows):]
            if any(w.cold_start for w in latest):
                # Cold windows read full KV until verification supplies scores.
                self._round = None
                return
            # Average actual reads across k draft steps to fit a per-step cost;
            # keep total draft wall time so existing controller fitting can divide by k.
            self.rounds.append(RoundResult(
                len(self.rounds), next(iter(budgets)), len(start_rows),
                sum(row[2] for row in start_rows), committed,
                t_draft_s=acc['draft_s'], t_verify_s=elapsed,
                drafted_tokens=sum(w.drafted_tokens for w in latest),
                accepted_tokens=sum(w.accepted_tokens for w in latest),
                draft_kv_tokens=round(acc['read_kv'] / self.k)))
            self._round = None
        elif phase == 'MIXED':
            raise RuntimeError('mixed forward cannot be used as a calibration round')

