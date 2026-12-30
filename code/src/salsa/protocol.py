# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""The Salsa communication protocol: what nodes say to each other, and what they refuse.

Every message travels in a signed envelope. A node refuses messages that are altered, repeated, stale,
from an unknown peer, or from a peer whose Salsa modules do not match its own.
"""
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from salsa.hint import ADDED, ELEMENTS, LEVELS, SIZE_BANDS
from salsa.eyes import LOOKS, PLACES
from salsa.manifest import CHANNELS, BASE_SCALARS, GRID

VERSION = "1.0"
MODULES = ["anatomy", "describe", "manifest", "eyes", "hint", "reader"]
HINT_FIELDS = set(ELEMENTS) | {"group", "size_band"}
FRESH_FOR = timedelta(minutes=10)
FEEDBACK_ACTIONS = {"accept", "down-weight", "reject"}


class Refused(Exception):
    """A message the protocol does not allow. The text says why."""


def stack_digest(extra=b""):
    """Fingerprint of the shared modules. extra: bytes of the trained descriptor network and reader."""
    h = hashlib.sha256(VERSION.encode())
    for name in MODULES:
        h.update((Path(__file__).parent / f"{name}.py").read_bytes())
    h.update(extra)
    return h.hexdigest()


def _need(ok, why):
    if not ok:
        raise Refused(why)


def _levels(values, names, what, low=-LEVELS, high=LEVELS):
    _need(isinstance(values, dict), f"{what} is not a set of named values")
    for name, value in values.items():
        _need(name in names, f"{what} uses an unsettled value: {name}")
        _need(type(value) is int and low <= value <= high, f"{what}.{name} is not a rounded level")


def _located(named, allowed, places):
    for name, row in named.items():
        _need(name in allowed, f"evidence uses an unsettled value: {name}")
        _need(len(row) == places and all(type(v) is int and abs(v) <= LEVELS for v in row), f"bad evidence {name}")


def check_hint(hint, vocabulary):
    """Allows only the listed fields, and only rounded values inside them."""
    expected = HINT_FIELDS | (set(ADDED) if set(ADDED) & set(hint) else set())
    _need(set(hint) == expected, f"fields not allowed or missing: {sorted(set(hint) ^ expected)}")
    _need(isinstance(hint["group"], str) and len(hint["group"]) <= 64, "bad group tag")
    _need(1 <= len(hint["manifests"]) <= 8, "a hint holds 1 to 8 manifests")
    for m in hint["manifests"]:
        _levels(m, vocabulary, "manifest")
    _levels(hint["expected_effect"], vocabulary, "expected effect")
    _need(set(hint["distinguishing"]) == {"values", "text"}, "bad distinguishing element")
    _levels(hint["distinguishing"]["values"], vocabulary, "distinguishing")
    _need(isinstance(hint["distinguishing"]["text"], str) and len(hint["distinguishing"]["text"]) <= 600, "text too long")
    region = hint["localisation"]
    _need(len(region) == GRID * GRID and all(type(v) is int and 0 <= v <= 3 for v in region), "bad localisation")
    _located(hint["evidence"], vocabulary, GRID * GRID)
    if "looks" in hint:
        _located(hint["looks"], LOOKS, len(PLACES))
        _need(set(hint["opinion"]) == {"expected_effect", "evidence", "looks"}, "bad opinion element")
        _levels(hint["opinion"]["expected_effect"], vocabulary, "opinion")
        _located(hint["opinion"]["evidence"], vocabulary, GRID * GRID)
        _located(hint["opinion"]["looks"], LOOKS, len(PLACES))
    if hint["class"] is not None:
        _need(set(hint["class"]) == {"label", "confidence"}, "bad class element")
        _need(0 <= hint["class"]["confidence"] <= 1, "bad class confidence")
    _need(0 <= hint["confidence"] <= 1, "bad confidence")
    for entry in hint["confidence_history"]:
        _need(set(entry) == {"node", "time", "evidence"}, "bad confidence history")
    _need(type(hint["size_band"]) is int and 0 <= hint["size_band"] < len(SIZE_BANDS) - 1, "bad size band")


@dataclass
class Peer:
    key: object
    digest: str = None
    last: int = 0


@dataclass
class Node:
    """One participant: its identity, settled vocabulary, known groups and peers."""
    name: str
    digest: str
    vocabulary: set = field(default_factory=lambda: set(BASE_SCALARS) | set(CHANNELS))
    clock: callable = lambda: datetime.now(timezone.utc)

    def __post_init__(self):
        self._key = Ed25519PrivateKey.generate()
        self.public_key = self._key.public_key()
        self.peers, self.groups, self.definitions, self.pending = {}, {}, {}, {}
        self.count, self.sent_bytes, self.received_bytes = 0, 0, 0
        self.needs_update = False

    # --- envelope -------------------------------------------------------------------------------
    def know(self, other):
        """Registers a peer's public key. How keys are first shared is outside the prototype."""
        self.peers[other.name] = Peer(other.public_key)

    def seal(self, kind, body):
        self.count += 1
        head = {"kind": kind, "version": VERSION, "digest": self.digest, "sequence": self.count,
                "sender": self.name, "time": self.clock().isoformat(), "body": body}
        raw = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
        packet = len(raw).to_bytes(4, "big") + raw + self._key.sign(raw)
        self.sent_bytes += len(packet)
        return packet

    def open(self, packet):
        """Checks an incoming packet and returns its content."""
        self.received_bytes += len(packet)
        size = int.from_bytes(packet[:4], "big")
        raw, signature = packet[4:4 + size], packet[4 + size:]
        try:
            message = json.loads(raw)
        except ValueError as error:
            raise Refused("unreadable message") from error
        peer = self.peers.get(message.get("sender"))
        _need(peer is not None, "unknown sender")
        try:
            peer.key.verify(signature, raw)
        except InvalidSignature as error:
            raise Refused("altered message or wrong sender") from error
        _need(message["version"] == VERSION, "different protocol version")
        _need(abs(self.clock() - datetime.fromisoformat(message["time"])) <= FRESH_FOR, "stale message")
        _need(message["sequence"] > peer.last, "repeated message")
        peer.last = message["sequence"]
        if message["kind"] == "HANDSHAKE":
            _need(message["digest"] == self.digest, "Salsa modules do not match")
            peer.digest = message["digest"]
        else:
            _need(peer.digest is not None, "no handshake yet")
            _need(message["digest"] == peer.digest, "modules changed since the handshake")
        return message

    # --- messages -------------------------------------------------------------------------------
    def handshake(self):
        return self.seal("HANDSHAKE", {"schema": sorted(HINT_FIELDS), "values": sorted(self.vocabulary)})

    def hint(self, hint):
        check_hint(hint, self.vocabulary)
        return self.seal("HINT", hint)

    def announce_value(self, name, field_name, definition):
        self.definitions[name] = definition
        self.vocabulary.add(name)
        return self.seal("VALUE_ANNOUNCE", {"name": name, "field": field_name, "definition": definition})

    def announce_group(self, tag, manifest, band, purity, parent=None):
        self.groups[tag] = {"manifest": manifest, "size_band": band, "purity_band": purity, "parent": parent}
        return self.seal("GROUP_ANNOUNCE", {"tag": tag, **self.groups[tag]})

    def retire_group(self, tag, into=None):
        """Retires a group, or merges it into another. Old references keep pointing at the right place."""
        self.groups[tag]["now"] = into
        return self.seal("GROUP_MERGE" if into else "GROUP_RETIRE", {"tag": tag, "into": into})

    def feedback(self, group, reply, fit, coverage, action, effect=None, verified=False):
        """Three separate parts: reply, descriptive fit, usefulness. An unverified effect is marked as such."""
        _need(action in FEEDBACK_ACTIONS, "unknown action")
        return self.seal("FEEDBACK", {
            "group": group, "reply": reply, "fit": {"match": round(fit, 2), "coverage": round(coverage, 2)},
            "usefulness": {"action": action, "effect": None if effect is None else round(effect, 2),
                           "basis": "local labels" if verified else "unverified"}})

    def receive(self, packet):
        """Opens a packet and gives the protocol's answer: (message, reply packet or None)."""
        message = self.open(packet)
        kind, body = message["kind"], message["body"]
        if kind == "HINT":
            try:
                check_hint(body, self.vocabulary)
            except Refused as why:
                if "unsettled value" in str(why):
                    return message, self.seal("CLARIFY", {"about": body["group"], "why": str(why)})
                return message, self.seal("NACK", {"about": body.get("group"), "why": str(why)})
            return message, self.seal("ACK", {"about": body["group"]})
        if kind == "VALUE_ANNOUNCE":
            known = self.definitions.get(body["name"])
            if not body["definition"].strip() or (known is not None and known != body["definition"]):
                return message, self.seal("CLARIFY", {"about": body["name"], "why": "definition missing or different"})
            self.definitions[body["name"]] = body["definition"]
            self.pending[body["name"]] = body  # usable only after the local update, see settle()
            self.needs_update = True
            return message, self.seal("ACK", {"about": body["name"]})
        if kind == "GROUP_ANNOUNCE":
            _levels(body["manifest"], self.vocabulary, "group manifest")
            self.groups[body["tag"]] = {k: v for k, v in body.items() if k != "tag"}
            self.needs_update = True
            return message, self.seal("GROUP_ACK", {"about": body["tag"]})
        if kind in ("GROUP_MERGE", "GROUP_RETIRE"):
            _need(body["tag"] in self.groups, "unknown group")
            self.groups[body["tag"]]["now"] = body["into"]
        return message, None

    def settle(self, name):
        """The node has done its local update for an announced value and may now use it."""
        self.pending.pop(name)
        self.vocabulary.add(name)
        self.needs_update = bool(self.pending)

    def resolve(self, tag):
        """Follows merges, so that an old group name still leads to the current group."""
        while self.groups[tag].get("now"):
            tag = self.groups[tag]["now"]
        return tag


class Relay:
    """A server that passes sealed packets on. It holds no key, so it cannot change them unnoticed."""

    def __init__(self):
        self.bytes = 0

    def forward(self, packet):
        self.bytes += len(packet)
        return bytes(packet)


def merge_history(histories):
    """Joins confidence histories. The newest entry for the same evidence replaces the older one."""
    latest = {}
    for entry in (e for h in histories for e in h):
        old = latest.get(entry["evidence"])
        if old is None or entry["time"] > old["time"]:
            latest[entry["evidence"]] = entry
    return list(latest.values())


def combine_confidence(hints):
    """Joins hints that support the same label. Each piece of evidence counts once."""
    best = {}
    for h in hints:
        key = frozenset(e["evidence"] for e in h["confidence_history"])
        best[key] = max(best.get(key, 0), h["confidence"])
    independent, seen = [], set()
    for key, c in sorted(best.items(), key=lambda kv: -kv[1]):
        if not key & seen:
            independent.append(c)
            seen |= key
    miss = 1.0
    for c in independent:
        miss *= 1 - c
    return 1 - miss, len(independent)


def winning_cluster(hints):
    """Groups hints by the label they support and returns (label, confidence, hints) of the strongest."""
    clusters = {}
    for h in hints:
        if h["class"] is not None:
            clusters.setdefault(h["class"]["label"], []).append(h)
    scored = {label: combine_confidence(hs)[0] for label, hs in clusters.items()}
    label = max(scored, key=scored.get)
    return label, scored[label], clusters[label], scored
