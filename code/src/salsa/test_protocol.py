# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Tests of the protocol rules."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from salsa import protocol as p
from salsa.hint import SIZE_BANDS
from salsa.manifest import GRID


def make_hint(**change):
    hint = {
        "group": "group-1", "manifests": [{"heart_to_chest_ratio": 5}], "localisation": [1] * GRID ** 2,
        "evidence": {"brightness": [2] * GRID ** 2}, "expected_effect": {"heart_to_chest_ratio": 6},
        "class": {"label": "Cardiomegaly", "confidence": 0.8},
        "distinguishing": {"values": {"heart_to_chest_ratio": 3}, "text": "Unlike look-alikes: ratio higher"},
        "confidence": 0.8, "confidence_history": [{"node": "A", "time": "2026-01-01T00:00:00", "evidence": "A:1"}],
        "size_band": 1}
    hint.update(change)
    return hint


@pytest.fixture
def pair():
    a, b = p.Node("A", "same"), p.Node("B", "same")
    a.know(b), b.know(a)
    b.receive(a.handshake()), a.receive(b.handshake())
    return a, b


def kind(node, packet):
    return node.open(packet)["kind"]


def test_good_hint_is_acknowledged(pair):
    a, b = pair
    message, reply = b.receive(a.hint(make_hint()))
    assert message["body"] == make_hint()
    assert kind(a, reply) == "ACK"


@pytest.mark.parametrize("extra", ["weights", "gradients", "logits", "pixels", "records", "patient_id"])
def test_forbidden_content_cannot_be_sent(pair, extra):
    with pytest.raises(p.Refused, match="not allowed"):
        pair[0].hint({**make_hint(), extra: [0.1, 0.2]})


@pytest.mark.parametrize("change", [
    {"evidence": {"brightness": [0.123] * GRID ** 2}}, {"evidence": {"brightness": [2] * 224 * 224}},
    {"localisation": [9] * GRID ** 2}, {"expected_effect": {"heart_to_chest_ratio": 0.51}}, {"confidence": 1.7},
    {"size_band": len(SIZE_BANDS)}])
def test_values_must_be_rounded_and_bounded(pair, change):
    with pytest.raises(p.Refused):
        pair[0].hint(make_hint(**change))


def test_receiver_checks_content_even_if_sender_does_not(pair):
    a, b = pair
    _, reply = b.receive(a.seal("HINT", {**make_hint(), "weights": [1]}))
    assert kind(a, reply) == "NACK"


def test_module_mismatch_is_refused():
    a, b = p.Node("A", "one"), p.Node("B", "two")
    a.know(b), b.know(a)
    with pytest.raises(p.Refused, match="do not match"):
        b.receive(a.handshake())


def test_no_hint_before_handshake():
    a, b = p.Node("A", "same"), p.Node("B", "same")
    b.know(a)
    with pytest.raises(p.Refused, match="no handshake"):
        b.receive(a.hint(make_hint()))


def test_altered_repeated_stale_and_unknown_are_refused(pair):
    a, b = pair
    packet = a.hint(make_hint())
    with pytest.raises(p.Refused, match="altered"):
        b.receive(packet.replace(b"Cardiomegaly", b"Pneumothorax"))
    b.receive(packet)
    with pytest.raises(p.Refused, match="repeated"):
        b.receive(packet)
    late = a.hint(make_hint())
    b.clock = lambda: datetime.now(timezone.utc) + timedelta(hours=1)
    with pytest.raises(p.Refused, match="stale"):
        b.receive(late)
    stranger = p.Node("Z", "same")
    with pytest.raises(p.Refused, match="unknown"):
        b.receive(stranger.handshake())


def test_new_value_must_be_settled_before_use(pair):
    a, b = pair
    announce = a.announce_value("ground_glass", "type_of_opacity", "Hazy area that does not hide the vessels")
    hint = make_hint(expected_effect={"ground_glass": 4})
    _, reply = b.receive(announce)
    assert kind(a, reply) == "ACK" and b.needs_update
    _, reply = b.receive(a.hint(hint))
    assert kind(a, reply) == "CLARIFY"
    b.settle("ground_glass")
    _, reply = b.receive(a.hint(hint))
    assert kind(a, reply) == "ACK" and not b.needs_update


def test_conflicting_definition_needs_clarification(pair):
    a, b = pair
    b.definitions["x"] = "one meaning"
    _, reply = b.receive(a.announce_value("x", "f", "another meaning"))
    assert kind(a, reply) == "CLARIFY" and "x" not in b.vocabulary


def test_group_announce_merge_and_old_names(pair):
    a, b = pair
    for tag in ("g1", "g2"):
        _, reply = b.receive(a.announce_group(tag, {"heart_to_chest_ratio": 4}, 2, "high"))
        assert kind(a, reply) == "GROUP_ACK"
    b.receive(a.retire_group("g1", into="g2"))
    assert b.resolve("g1") == "g2"


def test_feedback_keeps_three_parts_apart(pair):
    a, b = pair
    body = a.open(b.feedback("g", "ACK", 0.71, 0.4, "down-weight", 0.02))["body"]
    assert set(body) == {"group", "reply", "fit", "usefulness"}
    assert body["usefulness"]["basis"] == "unverified"


def test_relay_passes_hints_and_cannot_change_them(pair):
    a, b = pair
    relay = p.Relay()
    assert kind(a, b.receive(relay.forward(a.hint(make_hint())))[1]) == "ACK"
    changed = relay.forward(a.hint(make_hint())).replace(b'"confidence":0.8', b'"confidence":0.9')
    with pytest.raises(p.Refused, match="altered"):
        b.receive(changed)


def test_same_evidence_counts_once():
    one = make_hint(confidence=0.5)
    assert p.combine_confidence([one] * 5) == (0.5, 1)
    others = [make_hint(confidence=0.5, confidence_history=[{"node": n, "time": "t", "evidence": n}]) for n in "BCD"]
    assert p.combine_confidence(others)[0] == pytest.approx(0.875)


def test_newer_history_entry_replaces_older():
    old, new = {"node": "A", "time": "1", "evidence": "e"}, {"node": "A", "time": "2", "evidence": "e"}
    assert p.merge_history([[old], [new]]) == [new]


def test_agreeing_cluster_beats_one_outlier():
    agree = [make_hint(confidence=0.5, confidence_history=[{"node": n, "time": "t", "evidence": n}]) for n in "ABC"]
    outlier = make_hint(confidence=0.8, **{"class": {"label": "Normal", "confidence": 0.8}},
                        confidence_history=[{"node": "D", "time": "t", "evidence": "D"}])
    label, confidence, _, _ = p.winning_cluster(agree + [outlier])
    assert label == "Cardiomegaly" and confidence == pytest.approx(0.875)


def test_hint_is_plain_readable_text(pair):
    a, _ = pair
    packet = a.hint(make_hint())
    assert json.loads(packet[4:-64])["body"]["class"]["label"] == "Cardiomegaly"


def test_appearance_fields_travel_only_when_rounded_and_known(pair):
    a, b = pair
    looks = {"look_004": [1, 0, -2, 0, 0, 3, 0, 0]}
    opinion = {"expected_effect": {"heart_to_chest_ratio": 2}, "evidence": {"brightness": [1] * GRID ** 2}, "looks": looks}
    message, _ = b.receive(a.hint(make_hint(looks=looks, opinion=opinion)))
    assert message["body"]["looks"] == looks
    for bad in ({"looks": {"look_999": [0] * 8}}, {"looks": {"look_004": [0.5] * 8}}, {"looks": {"look_004": [1] * 9}},
                {"opinion": {**opinion, "scores": [0.1]}}):
        with pytest.raises(p.Refused):
            a.hint(make_hint(**{"looks": looks, "opinion": opinion, **bad}))
    with pytest.raises(p.Refused, match="missing"):
        a.hint(make_hint(looks=looks))
