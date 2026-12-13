"""Scoring equivalence and a side-effect-free memory probe."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')

from sparsespec_rl.grpo.rollouts import Generation, response_logprobs, _chunked_logprobs
from sparsespec_rl.grpo.train import verify_training_memory


class LogitsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(8, 31) * 5)
        self.device = self.table.device

    def forward(self, ids, **kwargs):
        keep = kwargs.get('logits_to_keep', 0)
        return SimpleNamespace(logits=self.table[ids[:, -keep:]])


@pytest.mark.parametrize('temperature', [0.7, 1.0, 2.0])
def test_cross_entropy_matches_original_logprobs_and_gradients(temperature):
    model = LogitsModel()
    prompt, response = (1, 3), (4, 5, 2)
    scores = response_logprobs(model, prompt, response, temperature)
    ids = torch.tensor([(*prompt, *response)])
    logits = model(ids, logits_to_keep=len(response) + 1).logits[0, :-1].float() / temperature
    actions = ids[0, len(prompt):]
    expected = logits.gather(-1, actions[:, None]).squeeze(-1) - logits.logsumexp(dim=-1)
    torch.testing.assert_close(scores, expected, rtol=1e-5, atol=2e-6)
    weights = torch.tensor([0.5, -1.2, 2.0])
    actual_grad, = torch.autograd.grad((scores * weights).sum(), model.table)
    expected_grad, = torch.autograd.grad((expected * weights).sum(), model.table)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize('temperature', [0.7, 1.0, 2.0])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_chunked_scoring_preserves_values_and_weighted_gradients(temperature, dtype):
    # Include multiple chunks and a partial final chunk, with zero and negative
    # output gradients as produced by GRPO advantages and clipped objectives.
    torch.manual_seed(9)
    logits = (torch.randn(259, 257) * 3).to(dtype).requires_grad_()
    actions = torch.randint(257, (259,))
    weights = torch.randn(259)
    weights[::5] = 0
    actual = _chunked_logprobs(logits, actions, temperature)
    expected = -torch.nn.functional.cross_entropy(logits.float() / temperature, actions, reduction='none')
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    actual_grad, = torch.autograd.grad((actual * weights).sum(), logits)
    expected_grad, = torch.autograd.grad((expected * weights).sum(), logits)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=2e-6)
    with torch.no_grad():
        untracked = _chunked_logprobs(logits, actions, temperature)
    torch.testing.assert_close(untracked, expected.detach(), rtol=1e-5, atol=2e-6)


def test_bf16_scoring_does_not_retain_fp32_vocabulary_matrices():
    logits = torch.randn(259, 257, dtype=torch.bfloat16, requires_grad=True)
    actions = torch.randint(257, (259,))
    saved = []
    def pack(tensor):
        saved.append((tensor.dtype, tuple(tensor.shape)))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        scores = _chunked_logprobs(logits, actions, 1.0)
    assert saved
    assert not any(dtype == torch.float32 and len(shape) == 2 and shape[-1] == 257
                   for dtype, shape in saved)
    scores.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_memory_probe_leaves_policy_and_rng_unchanged():
    model = LogitsModel().eval()
    weights = model.table.detach().clone()
    state = torch.get_rng_state().clone()
    args = SimpleNamespace(backend='hf', gradient_checkpointing=False)
    verify_training_memory(model, (1, 3), Generation(4, 1.0), args)
    torch.testing.assert_close(model.table, weights, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), state)
    assert model.table.grad is None
    assert not model.training


def test_memory_probe_failure_discards_gradients_and_restores_mode():
    model = LogitsModel().eval()
    model.table.grad = torch.ones_like(model.table)
    args = SimpleNamespace(backend='hf', gradient_checkpointing=True)
    # Invalid token exercises the same cleanup used after a CUDA OOM.
    with pytest.raises(IndexError):
        verify_training_memory(model, (100,), Generation(4, 1.0), args)
    assert model.table.grad is None
    assert not model.training
