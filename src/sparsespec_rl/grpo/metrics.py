"""Compact inference measurements retained in resumable training history."""


def compact_record(row):
    return {key: value for key, value in row.items()
            if key not in ('run', 'budget_decisions', 'inference_metrics')}


def inference_summary(metrics):
    controller = metrics.get('controller_summary', {})
    budgets = controller.get('by_budget', {})
    drafted = sum(b.get('drafted', 0) for b in budgets.values())
    accepted = sum(b.get('accepted', 0) for b in budgets.values())
    committed = sum(b.get('committed', 0) for b in budgets.values())
    verified = committed - accepted
    return dict(score_sharing=metrics.get('score_sharing'), drafted_tokens=drafted, accepted_tokens=accepted,
                sampler_committed_tokens=committed, verified_requests=verified,
                acceptance_rate=accepted / drafted if drafted else None,
                sampler_tau=committed / verified if verified else None,
                budget_iterations={b: v.get('iterations', 0) for b, v in budgets.items()},
                controller_decide_seconds=controller.get('decide_s'),
                controller_hook_seconds=controller.get('overhead', {}).get('hook_s'),
                controller_switches=controller.get('controller_stats', {}).get('switches'),
                peak_engine_gpu_bytes=metrics.get('peak_gpu_memory_bytes'),
                kv_pool_tokens=metrics.get('kv_pool_tokens'))
