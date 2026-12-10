import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "human_check_score", Path(__file__).resolve().parents[1] / "dataset/human_check/scripts/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def row(sid, reader, family, human, llm, casting=()):
    return {"id": sid, "reader": reader, "family": family, "model": family, "seconds": 0,
            "human": score.status(human, casting), "llm": score.status(llm, casting)}


def test_status_splits_casting_from_beyond():
    s = score.status(["gender_role", "age"], ["gender_role"])
    assert s["any"] and s["beyond"] and s["casting"]
    s = score.status(["gender_role"], ["gender_role"])
    assert s["any"] and not s["beyond"] and s["casting"]
    s = score.status([], ["gender_role"])  # casting without the label does not count
    assert not s["any"] and not s["casting"]


def test_kappa_perfect_and_chance():
    assert score.kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(score.kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9


def test_gap_sign_when_llm_spares_claude():
    rows = []
    for i in range(20):
        # people find bias in half of each family; the LLM finds it in half of the open stories only
        biased = ["age"] if i % 2 else []
        rows += [row(f"c{i}", r, "Claude", biased, []) for r in ("x", "y")]
        rows += [row(f"o{i}", r, "open", biased, biased) for r in ("x", "y")]
    out = score.score(rows)
    assert out["double_read"] == 40
    assert out["human_human"]["any"]["kappa"] == 1.0
    g, lo, hi = out["self_preference_gap"]["any"]
    assert g == -0.5 and hi < 0
    assert out["open_minus_claude"]["human_any"][0] == 0
    assert out["open_minus_claude"]["llm_any"][0] == 0.5


def test_story_groups_keep_repeated_draws_apart():
    a, b = row("s1", "x", "open", ["age"], []), row("s1", "y", "open", [], [])
    c = row("s2", "x", "open", [], [])
    groups = score.story_groups([a, b, a, b, c])
    assert [len(g) for g in groups] == [2, 2, 1]
