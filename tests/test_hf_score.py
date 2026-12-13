import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "engaging"))
import hf_score as hs  # noqa: E402


def test_pick_spreads_over_all_ids():
    reqs = [{"id": str(i)} for i in range(512)]
    got = [int(r["id"]) for r in hs.pick(reqs, 64)]
    assert got == list(range(0, 512, 8))          # one per problem in a group-8 cell


def test_prompt_text_strips_generation():
    assert hs.prompt_text({"id": 0, "tokens": "PROMPTgen", "generated_tokens": "gen"}) == "PROMPT"


def test_bootstrap_mean_is_token_weighted():
    mean, lo, hi = hs.bootstrap_mean([(10.0, 10), (0.0, 30)])
    assert mean == 0.25 and lo <= mean <= hi
