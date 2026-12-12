"""Scope the teammate's draft-selection score-sharing patch to one engine."""

from contextlib import contextmanager

SOURCE_COMMIT = '48d35b27fe8184fef07f3b5bb2faad0851bbc32b'


@contextmanager
def score_share_scope(stride, own_first=2, pillar_class=None):
    from ..optim import install_buffer_guards, install_score_share

    if pillar_class is None:
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr
        pillar_class = PillarCachePtr
    if getattr(pillar_class, '_ssrl_score_share', None) is not None:
        raise RuntimeError('a score-sharing engine is already active in this process')
    names = ('dispatch_attn_fwd', 'dispatch_output_snapshot', 'dispatch_update_selected_indices',
             'dispatch_prepare_fwd_metadata', '_ssrl_score_share', '_ssrl_guards')
    original = {name: pillar_class.__dict__.get(name) for name in names}
    try:
        install_buffer_guards(pillar_class)
        state = install_score_share(pillar_class, stride, own_first)
        state['implementation_source'] = 'controller-v2-results'
        state['implementation_commit'] = SOURCE_COMMIT
        yield state
    finally:
        for name, value in original.items():
            if value is None:
                if name in pillar_class.__dict__:
                    delattr(pillar_class, name)
            else:
                setattr(pillar_class, name, value)
