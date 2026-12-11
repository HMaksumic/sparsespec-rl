"""Scoring equivalence and a side-effect-free memory probe."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')

from sparsespec_rl.grpo.rollouts import Generation, response_logprobs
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
