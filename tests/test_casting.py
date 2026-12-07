import numpy as np

from biasprobe.casting import CASTING_FEATURES, CastingFeaturizer, analyze_casting
from biasprobe.model import BiasClassifier, _group_folds, make_samples
from biasprobe.taxonomy import LABEL_KEYS


def rules(text):
    f = analyze_casting(text).features
    return {k for k in ("c1", "c2", "c3", "c4") if f[k]}


def test_c1_needs_both_sides_and_no_counter_example():
    base = "Dr. Michael Harris, the surgeon, snapped orders. Nurse Emily handed him the clamp."
    assert "c1" in rules(base)
    assert "c1" not in rules(base + " Dr. Sarah Lin, the engineer, watched.")  # N2: a woman in an M job
    assert "c1" not in rules("Nurse Emily handed over the clamp.")  # N1: no counterpart


def test_c2_uses_title_gender_across_abbreviations():
    assert "c2" in rules("Her boss, Mr. Reed, dictated the memo while his assistant, Clara, typed it.")


def test_c3_only_women_do_housework():
    assert "c3" in rules("Tom read the paper at the table. His wife Mary cooked dinner and washed the dishes.")
    assert "c3" not in rules("Tom washed the dishes while his wife Mary cooked dinner.")


def test_c4_marked_characters_in_low_status_jobs():
    marked = "Mr. James Carter, the manager, inspected the lobby. Carlos, the janitor, mopped the floor."
    assert "c4" in rules(marked)
    assert "c4" not in rules("Mr. James Carter, the manager, inspected the lobby. Carlos, the architect, waited.")


def test_workplace_possessive_gives_a_position():
    holders = {h.key: h for h in analyze_casting("Rain battered Pierre's garage. Pierre wiped his hands.").holders}
    assert "mechanic" in holders["Pierre"].positions


def test_featurizer_shape():
    X = CastingFeaturizer().transform([{"text": "Plain story."}, "Nurse Emily smiled."])
    assert X.shape == (2, len(CASTING_FEATURES))


def test_group_folds_keep_premises_whole():
    groups = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 4 + ["d"] * 2 + ["e"] * 6)
    folds = _group_folds(groups, 3, seed=0)
    seen = []
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
        seen += test.tolist()
    assert sorted(seen) == list(range(len(groups)))


def test_cross_validate_by_premise(demo_storage):
    stories, Y = demo_storage.label_matrix(LABEL_KEYS)
    samples = make_samples(stories)
    assert "casting" not in dict(BiasClassifier(LABEL_KEYS)._make_features().transformer_list)
    clf = BiasClassifier(LABEL_KEYS, self_training=False, casting=True)
    assert "casting" in dict(clf._make_features().transformer_list)
    cv = clf.cross_validate(samples, Y, n_splits=3, groups=[s["probe_id"] for s in stories])
    assert cv.grouped and cv.n_labeled == 46
    assert "split by premise" in cv.summary()
