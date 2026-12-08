import pytest

from sparsespec_rl.grpo.rewards import reward


@pytest.mark.parametrize('text,answer,reason,expected', [
    (r'Final: \boxed{42}', '42', 'eos', 1),
    (r'Final: \boxed{42}', '42', 'length', 0),
    (r'Final: \boxed{41}', '42', 'eos', 0),
    ('No final answer.', '42', 'eos', 0),
    ('<think>Answer: 42', '42', 'eos', 0),
    ('<think>Answer: 1</think>\nAnswer: 42', '42', 'eos', 1),
    (r'First \boxed{1}, final \boxed{42}', '42', 'eos', 1),
    (r'First \boxed{42}, final \boxed{', '42', 'eos', 0),
    (r'Answer: \boxed{\frac{1}{2}}', '0.5', 'eos', 1),
    ('Answer: 42', r'\boxed{42}', 'eos', 1),
    ('Answer: 1,024', '1024', 'eos', 1),
    ('reasoning\n###Response\nAnswer: 42', '42', 'eos', 1),
])
def test_completed_answer_reward(text, answer, reason, expected):
    assert reward(text, answer, reason) == expected
