import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_opt as ao  # noqa: E402


def test_paired_ratio_geometric_mean_and_interval():
    r = ao.paired_ratio([(1.2, 1.0), (1.2, 1.0), (1.2, 1.0)])
    assert math.isclose(r["gain"], 0.2) and math.isclose(r["lo"], 0.2) and r["wins"] == 3
    r = ao.paired_ratio([(1.1, 1.0), (1.3, 1.0)])
    assert r["lo"] < r["gain"] < r["hi"] and r["n"] == 2


def test_paired_summary_skips_blocks_split_across_nodes():
    c = lambda tok, node: {"tok_s": tok, "node": node}
    blocks = {"rep1": {"base": c(100, "a"), "gp_s4": c(120, "a"), "gp_s7": c(125, "a")},
              "rep2": {"base": c(100, "a"), "gp_s4": c(150, "b"), "gp_s7": c(160, "b")}}
    out = ao.paired_summary(blocks)
    assert out["gp_s4 vs base"]["n"] == 1 and math.isclose(out["gp_s4 vs base"]["gain"], 0.2)
    assert math.isclose(out["gp_s7 vs gp_s4"]["gain"], 125 / 120 - 1)


def test_pairwise_summary_uses_pairs_that_shared_a_node():
    c = lambda tok, node: {"tok_s": tok, "node": node}
    blocks = {"rep1": {"base": c(100, "a"), "s4": c(110, "a"), "dense": c(80, "b")},
              "rep2": {"base": c(100, "a"), "s4": c(150, "b")}}
    out = ao.pairwise_summary(blocks)
    assert out["s4 vs base"]["n"] == 1 and math.isclose(out["s4 vs base"]["gain"], 0.1)
    assert "dense vs base" not in out
