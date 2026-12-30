# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Grouping, hint building, matching and checkpoint rules on small made-up data."""
import numpy as np
import pytest
import torch

from salsa import grouping, learn
from salsa.check import CARDS, Checker
from salsa.confirm import (LEAST_USUAL, Confirmer, GapConfirmer, alike, closeness, compare, guarded, most_spoiled, own_skill,
                           particular, placed, rule_for, settled, settled_by_third, steadiness, try_out, usual)
from salsa.eyes import PLACES, Basis, describe, fold
from salsa.hint import MIN_GROUP, View, build, expected_hits, group_confidence
from salsa.manifest import BASE_SCALARS
from salsa.reader import match, match_whole

GRID = 12


def made_up(n=3000, seed=0, positives=0.1):
    """Pattern: field 0 is higher, and channel 0 is brighter in one corner."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < positives
    scalars, cells = rng.normal(size=(n, 5)), rng.normal(size=(n, 2, GRID, GRID))
    scalars[y, 0] += 1.5
    cells[y, 0, 8:, 8:] += 1.0
    return y, scalars, cells


def view(scalars, cells):
    return View.of(scalars, cells, [f"s{k}" for k in range(5)], ["c0", "c1"], ridge=1.0, device="cpu")


def test_receiver_finds_pattern_without_labels():
    y, s, c = made_up(seed=1)
    hint = build(view(s, c), y, "g", "A", label="X", confidence=0.8)
    y2, s2, c2 = made_up(seed=2)
    score = match(view(s2, c2), hint)["all"].numpy()
    assert score[y2].mean() > score[~y2].mean() + 1


def test_guidance_points_at_the_pattern():
    y, s, c = made_up()
    region = np.array(build(view(s, c), y, "g", "A")["localisation"]).reshape(GRID, GRID)
    assert region[8:, 8:].mean() > 2 * region[:8, :8].mean()


def test_small_groups_make_no_hint():
    y, s, c = made_up()
    y = np.zeros_like(y)
    y[:MIN_GROUP - 1] = True
    with pytest.raises(ValueError):
        build(view(s, c), y, "g", "A")


def test_null_field_carries_no_evidence():
    y, s, c = made_up()
    s[:, 0] = np.where(np.arange(len(s)) % 2 == 0, np.nan, s[:, 0])
    z = view(s, c).scalars[::2, 0]
    assert torch.all(z == 0)


def test_confidence_needs_recall_accuracy_and_records():
    assert group_confidence(0.9, 0.9, 1000) > group_confidence(0.9, 0.9, 20) > 0
    assert group_confidence(0.9, 0.5, 1000) == 0
    assert group_confidence(0.9, 0.9, 1000) > group_confidence(0.4, 0.9, 1000)


def test_tie_goes_to_the_steadier_group():
    scores = np.array([[0.6, 0.6, 0.1], [0.2, 0.7, 0.1]])
    steady = np.array([[0.2, 0.9, 1.0], [0.9, 0.1, 0.9]])
    assert grouping.primary_group(scores, steady).tolist() == [1, 1]


def test_decision_rules():
    p = learn.Policy(accept_from=0.5, reject_below=0.3)
    assert [learn.decide(c, p) for c in (0.8, 0.4, 0.1)] == ["accept", "down-weight", "reject"]
    assert learn.decide(0.8, p, own_confidence=0.9) == "reject"
    assert learn.decide(0.8, p, own_confidence=0.6) == "accept"


def test_checkpoint_restores_model_and_labels_together():
    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parts = torch.nn.ModuleDict({"own": torch.nn.Linear(2, 1)})
    model, labels = Small(), np.array([0, 1, 0])
    before = model.parts["own"].weight.clone()
    safe = learn.Checkpoint(model, labels)
    model.parts["new"] = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.parts["own"].weight += 1
    labels[0] = 1
    labels = safe.restore(model)
    assert list(model.parts) == ["own"] and torch.equal(model.parts["own"].weight, before)
    assert labels.tolist() == [0, 1, 0]


def whole_view(seed):
    """As made_up, with appearance fields in which only field 1 shows the pattern."""
    y, s, c = made_up(seed=seed)
    looks = np.random.default_rng(seed + 50).normal(size=(len(y), 3, len(PLACES)))
    looks[y, 1] += 0.7
    return y, View.of(s, c, [f"s{k}" for k in range(5)], ["c0", "c1"], ridge=1.0, device="cpu", looks=looks,
                      look_names=["look_000", "look_001", "look_002"])


def test_whole_hint_works_by_label_and_by_opinion():
    y, sender = whole_view(1)
    hint = build(sender, y, "g", "A", label="X")
    assert "looks" in hint and set(hint["opinion"]) == {"expected_effect", "evidence", "looks"}
    y2, receiver = whole_view(2)
    scores = match_whole(receiver, hint)
    for name in ("looks", "whole", "opinion"):
        s = scores[name].numpy() / scores[name].std().item()
        assert s[y2].mean() > s[~y2].mean() + 1


def test_opinion_holds_no_single_record():
    y, sender = whole_view(1)
    opinion = build(sender, y, "g", "A")["opinion"]
    rows = [v for part in ("evidence", "looks") for row in opinion[part].values() for v in row]
    assert all(type(v) is int and abs(v) <= 7 for v in rows + list(opinion["expected_effect"].values()))


def test_sender_expects_more_hits_from_a_real_pattern():
    y, sender = whole_view(1)
    assert expected_hits(sender, y, "g", "A") > expected_hits(sender, np.random.default_rng(0).permutation(y), "g", "A") + 5


def test_hint_whose_parts_disagree_is_rejected():
    look = {"agreement": [0.7, 0.1], "evidence for the name": [1.0, 1.0, 0.0], "nearest known pattern": None}
    checker = Checker()
    checker.agreement_limit = np.array([0.4, 0.4])
    assert checker(look)[0] == "reject"


def test_doubtful_hint_is_held_to_the_senders_claim():
    checker = Checker()
    checker.share, checker.floor = 0.5, 4
    assert [checker.after_look(yes, 12) for yes in (3, 5, 6)] == ["reject", "reject", "accept"]


def test_every_definition_uses_known_measurements():
    known = set(BASE_SCALARS)
    for card in CARDS.values():
        assert card["text"] and all(n in known or n.startswith("peak_") for n in card["measures"])


def test_basis_keeps_what_varies_and_descriptions_name_it():
    rng = np.random.default_rng(0)
    named = rng.normal(size=(2000, 2))
    cells = np.zeros((2000, 16, 500), np.float32)
    cells[:, :, 0] = named[:, :1] * 5
    cells += rng.normal(size=cells.shape) * 0.1
    basis = Basis.fit(cells, device="cpu")
    out = basis(cells)
    assert out.shape == (2000, 384, len(PLACES)) and fold(cells).shape == (2000, 8, 500)
    texts, known = describe(torch.from_numpy(out.astype(np.float32)), torch.from_numpy(named).float(), ["size", "age"], top=1)
    assert "size" in texts[0] and known[0] > 0.9


def test_second_hospital_confirms_only_the_right_pattern():
    (y1, sender), (_, receiver), (y3, second) = whole_view(1), whole_view(2), whole_view(3)
    right = build(sender, y1, "g", "A", label="X")
    wrong = build(sender, np.random.default_rng(0).permutation(y1), "g", "A", label="X")
    own, reached = build(second, y3, "g", "C", label="X"), own_skill(second, y3, "X", "C")
    steady, seen = steadiness(second, y3, "X", "C"), {}
    for name, hint in (("right", right), ("wrong", wrong)):
        alike = compare(receiver, match_whole(receiver, hint), match_whole(receiver, own))
        seen[name] = (try_out(second, y3, hint, reached), closeness(alike, steady, {}, {}))
    confirmer = Confirmer(share=0.8, alike=0.6, lead=0.6)
    assert confirmer(*seen["right"]) == "accept" and confirmer(*seen["wrong"]) == "reject"


def test_one_voice_alone_never_settles_a_hint():
    confirmer = Confirmer(share=0.8, alike=0.6, lead=0.2)
    assert confirmer(1.0, (0.1, 0.1)) == "in doubt" and confirmer(0.0, (0.9, 0.9)) == "in doubt"


def test_a_hint_closer_to_another_known_pattern_is_noticed():
    usual = {"Y": 0.3}
    same, renamed = closeness(0.7, 0.9, {"Y": 0.3}, usual), closeness(0.7, 0.9, {"Y": 0.95}, usual)
    confirmer = Confirmer(share=0.8, alike=0.6, lead=0.4)
    assert confirmer(0.9, same) == "accept" and confirmer(0.9, renamed) == "in doubt"


def test_an_unsteady_second_hint_cannot_excuse_everything():
    assert closeness(0.3, 0.01, {}, {}) == closeness(0.3, 0.5, {}, {})


def test_confirmation_is_one_rounded_number():
    y, view = whole_view(1)
    answer = try_out(view, y, build(view, y, "g", "A"), 0.5)
    assert 0 <= answer <= 1.2 and abs(answer / 0.05 - round(answer / 0.05)) < 1e-6


def test_a_hint_that_rounded_to_nothing_finds_nothing():
    y, view = whole_view(1)
    hint = build(view, y, "g", "A")
    empty = {**hint, "expected_effect": {}, "evidence": {}, "looks": {}, "opinion": {"expected_effect": {}, "evidence": {}, "looks": {}}}
    assert try_out(view, y, empty, 0.5) == 0 and compare(view, match_whole(view, hint), match_whole(view, empty)) == 0


def test_the_shared_part_of_hints_is_taken_out():
    rng = np.random.default_rng(0)
    ill, a, b = rng.normal(size=(3, 4000))
    known = placed(np.stack([ill + rng.normal(size=4000) * 0.5 for _ in range(6)]))
    one, two = placed(ill + 0.5 * a), placed(ill + 0.5 * b)  # two different findings that share "looks ill"
    assert alike(one, two) > 0.6 and abs(alike(particular(one, known), particular(two, known))) < 0.45
    assert alike(particular(one, known), particular(placed(ill * 0.8 + 0.5 * a), known)) > 0.9


def test_a_wider_gap_lowers_what_is_asked():
    rng = np.random.default_rng(0)
    usual_values = np.repeat([0.9, 0.5], 400)
    good = np.tile([True, False], 400)
    value = usual_values * np.where(good, 1.0, 0.3) + rng.normal(size=800) * 0.05
    rows = np.stack([value, usual_values, np.zeros(800)], 1)
    rule = GapConfirmer().fit(rows, rows, good, np.ones(800))
    far, near = rule.voices([0.5, 0.5, 0], [0.5, 0.5, 0]), rule.voices([0.5, 0.9, 0], [0.5, 0.9, 0])
    assert settled(far) == "accept" and settled(near) != "accept"
    assert settled(rule.voices([0.1, 0.5, 0], [0.1, 0.5, 0])) == "reject"


def test_guarded_numbers_leave_a_dishonest_hospital_nothing_to_claim():
    honest, claimed = guarded([0.5, 0.35, 0.1], 0.8), guarded([0.5 * (0.8 / 0.5) ** 0.5, 0.35, 0.1], 0.5)
    assert np.allclose(honest, claimed)  # its word on how steady its hint is changes nothing
    assert guarded([0.5, 0.0, 0.1], 0.8)[1] == LEAST_USUAL == most_spoiled([0.5, 0.35, 0.1], 0.8)[1]


def test_spoiled_numbers_raise_the_receivers_limit():
    rng = np.random.default_rng(0)
    good = np.arange(800) % 2 == 0
    rows = np.stack([rng.normal(np.where(good, 0.6, 0.3), 0.1), np.full(800, 0.5) + rng.normal(0, 0.05, 800), rng.normal(0, 0.05, 800)], 1)
    spoiled = rows + [0.1, 0, 0]
    plain, strict = GapConfirmer().fit(rows, rows, good, np.ones(800)), GapConfirmer().fit(rows, rows, good, np.ones(800), spoiled=spoiled)
    passed = [np.mean([rule.voices(r, r)[1] == 1 for r in spoiled[~good]]) for rule in (plain, strict)]
    assert strict.yes[0] == plain.yes[0] and passed[0] > 0.05 >= passed[1]


def test_three_of_four_voices_settle_a_doubt():
    assert settled_by_third((1, 0), (1, 1)) == "accept" and settled_by_third((1, -1), (0, 1)) == "in doubt"
    assert settled_by_third((-1, 1), (-1, -1)) == "reject"


def test_few_shared_findings_keep_the_gap_near_its_start():
    assert usual([], 0.6) == 0.6 and abs(usual([0.2], 0.6) - 0.2) > abs(usual([0.2] * 6, 0.6) - 0.2)


def test_the_gap_decides_which_rule_applies():
    assert rule_for(0.6) == "one system" and rule_for(0.3) == "different systems"
