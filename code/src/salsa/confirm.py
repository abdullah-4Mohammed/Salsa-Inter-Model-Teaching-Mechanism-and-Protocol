# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""A second hospital confirms a hint. No person is needed when both answers agree.

The second hospital has its own labels for the finding that the hint names. It does two things:
1. It tries the hint on its own labelled images, and answers with one rounded number: how well the hint finds
   the finding there, compared with a hint of its own.
2. It sends its own hint, and how well that hint repeats itself. The receiver compares both hints on its own
   images, also with the other patterns it knows, so it does not depend on the second hospital's word alone.

Two yes accept the hint, two no reject it. When they differ the hint stays in doubt, and a person or a third
hospital is needed. The limits are learned in Phase 0, on public findings only.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from salsa.hint import MIN_GROUP, build
from salsa.reader import match_whole


def fit_score(scores):
    """How well each image fits a hint, by all of its parts together. A part that rounded to nothing counts as zero."""
    a, b = (v / v.std().clamp(min=1e-9) for v in (scores["whole"], scores["opinion"]))
    return (a + b).cpu().numpy()


def skill(score, y):
    """How far a score ranks positive records above the others: 0 is guessing, 1 is perfect."""
    y = np.asarray(y) > 0.5
    r = rankdata(score)
    n, m = y.sum(), (~y).sum()
    return float(2 * (r[y].sum() - n * (n + 1) / 2) / (n * m) - 1)


def own_skill(view, labels, name, node, parts=4, seed=0):
    """What a hint of the second hospital's own reaches on records it was not made from."""
    y, sure = np.asarray(labels) > 0.5, np.isfinite(labels)  # a record without a clear label is left out
    part, out = np.random.default_rng(seed).permutation(len(y)) % parts, []
    for k in range(parts):
        kept, used = (part == k) & sure, (part != k) & sure
        if y[used].sum() < MIN_GROUP or y[kept].sum() < 5:
            continue
        hint = build(view, y, name, node, rows=np.flatnonzero(used))
        out.append(skill(fit_score(match_whole(view, hint))[kept], y[kept]))
    return float(np.mean(out)) if out else None


def try_out(view, labels, hint, reached):
    """The second hospital's answer: the hint's skill on its own labelled images, as a share of its own hint's skill.

    Rounded to steps of 0.05 and kept between 0 and 1.2, so that it says little about single records.
    """
    share = skill(fit_score(match_whole(view, hint)), labels) / max(reached, 0.05)
    return round(float(np.clip(round(share / 0.05) * 0.05, 0, 1.2)), 2)


def compare(view, first, second):
    """How alike two hints rank the receiver's own images, from -1 to 1. first, second: output of match_whole."""
    a, b = (rankdata(fit_score(s)) for s in (first, second))
    if np.ptp(a) == 0 or np.ptp(b) == 0:  # an empty hint says nothing
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def steadiness(view, labels, name, node, seed=0):
    """How well the second hospital's own hint repeats itself: two hints from separate halves of its records are
    compared on its own images. The result is scaled to the full number of records (Spearman and Brown)."""
    y, sure = np.asarray(labels) > 0.5, np.isfinite(labels)
    half = np.random.default_rng(seed).permutation(len(y)) % 2 == 0
    halves = (half & sure, ~half & sure)
    if min(y[k].sum() for k in halves) < MIN_GROUP:
        return None
    a, b = (match_whole(view, build(view, y, name, node, rows=np.flatnonzero(k))) for k in halves)
    r = max(compare(view, a, b), 0.0)
    return round(2 * r / (1 + r), 2)


def closeness(alike, steady, others, usual, least=0.5):
    """What the receiver concludes from its own comparison of the two hints. Two numbers, higher is better.

    alike: how alike both hints rank the receiver's images. steady: how well the second hospital's hint repeats
    itself; a hint made from few records is allowed to agree less, down to a floor so that it cannot excuse much.
    others and usual: how alike the first and the second hint are to each other pattern the receiver knows. A
    genuine hint is not closer to another known pattern than the second hospital's hint is.
    """
    noise = max(steady or least, least) ** 0.5
    ahead = max((others[n] - 0.5 * usual[n] / noise for n in others), default=0.0)
    return alike / noise, alike / noise - ahead


class Confirmer:
    """Joins the second hospital's answer with the receiver's own comparison of the two hints."""

    def __init__(self, share=0.7, alike=0.5, lead=0.2):
        self.share, self.alike, self.lead = share, alike, lead

    def fit(self, shares, closes, genuine, keep=0.98):
        """The limits that `keep` of the genuine practice hints pass, each on its own."""
        genuine = np.asarray(genuine, bool)
        self.share = float(np.quantile(np.asarray(shares)[genuine], 1 - keep))
        self.alike, self.lead = (float(v) for v in np.quantile(np.asarray(closes)[genuine], 1 - keep, axis=0))
        return self

    def __call__(self, share, close):
        answers = (share >= self.share, close[0] >= self.alike and close[1] >= self.lead)
        return "accept" if all(answers) else "in doubt" if any(answers) else "reject"


# The two hospitals may belong to different health systems.
#
# Both voices look only at what is particular to a hint: the part that the hints of the other known patterns explain is
# taken out first, because every finding also carries a common part, "this chest looks ill". Both voices are then judged
# against the gap between the two hospitals, measured with the hints of findings that both already know.

TAKEN_OUT = 1.0          # smoothing when the shared part is taken out, chosen on public findings
USUAL_SHARE, USUAL_LIKENESS, WEIGHT = 0.6, 0.35, 2  # starting values of the gap; they count as much as two findings


def placed(scores):
    """Places the images by rank for each hint, on one common scale."""
    x = np.asarray(scores, float)
    r = ((rankdata(x, axis=-1) - 0.5) / x.shape[-1] - 0.5) * (np.ptp(x, axis=-1, keepdims=True) > 0)
    return r / np.sqrt((r ** 2).mean(-1, keepdims=True) + 1e-12)


def particular(score, known):
    """What a hint says beyond the known patterns. score: (images), known: (patterns, images), both from `placed`."""
    if len(known) == 0:
        return score
    n = known.shape[1]
    weight = np.linalg.solve(known @ known.T / n + TAKEN_OUT * np.eye(len(known)), known)
    return score - (score @ known.T / n) @ weight


def alike(a, b):
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean() + 1e-12))


class SecondHospital:
    """The second hospital's part. It holds images with labels; `own` has one entry for each finding it knows, made by
    itself: y (labels, NaN is unknown), apart (scores of its own hints on records they were not made from) and
    halves (scores of two hints from separate halves of its records)."""

    def __init__(self, own, known):
        """known: scores on its images of the hints of the patterns that both sides hold."""
        self.own, self.known, self.kept = own, known, {}

    def prepared(self, finding, without):
        key = finding, tuple(sorted(without))
        if key not in self.kept:
            others = [v for k, v in self.known.items() if k != finding and k not in without]
            others = np.stack(others) if others else np.zeros((0, len(self.own[finding]["y"])))
            best = {f: max(self.found(particular(o["apart"], others), f), 0.05) for f, o in self.own.items()}
            r = max(alike(*(particular(h, others) for h in self.own[finding]["halves"])), 0.0)
            self.kept[key] = others, best, 2 * r / (1 + r)
        return self.kept[key]

    def found(self, score, finding):
        y = self.own[finding]["y"]
        sure = np.isfinite(y)
        return skill(score[sure], y[sure])

    def voice(self, score, finding, without=()):
        """How much of its own hint's skill the hint reaches for the finding, and at most for any other finding."""
        others, best, _ = self.prepared(finding, without)
        rest = particular(score, others)
        share = {f: self.found(rest, f) / best[f] for f in self.own}
        return share[finding], max([v for f, v in share.items() if f != finding], default=0.0)

    def steady(self, finding, without=()):
        return self.prepared(finding, without)[2]


class Receiver:
    """The receiver's part. It has no labels for the finding; it compares hints on its own images."""

    def __init__(self, second, known):
        """second: scores on its images of the second hospital's hints. known: the same for the patterns it knows."""
        self.second, self.known = second, known

    def voice(self, score, finding, steady, without=(), second=None):
        """How alike the hint is to the second hospital's hint, and at most to any other known pattern."""
        others = np.stack([v for k, v in self.known.items() if k != finding and k not in without])
        rest = particular(score, others)
        likeness = alike(rest, particular(self.second[finding] if second is None else second, others))
        return likeness / max(steady, 0.5) ** 0.5, max(alike(rest, particular(v, others)) for v in others)


def usual(values, start):
    """The usual value between two hospitals. With few shared findings it stays close to the starting value."""
    return (sum(values) + WEIGHT * start) / (len(values) + WEIGHT)


def gap(hospital, receiver, finding, without=()):
    """What a genuine hint normally reaches between these two hospitals, from the findings that both sides know."""
    shared = [f for f in hospital.own if f != finding and f not in without and f in receiver.known]
    out = (finding, *without)
    shares = [hospital.voice(hospital.known[f], f, out)[0] for f in shared]
    likes = [receiver.voice(receiver.known[f], f, hospital.steady(f, out), out)[0] for f in shared]
    return usual(shares, USUAL_SHARE), usual(likes, USUAL_LIKENESS)


LEAST_USUAL = 0.3  # chosen on public findings, among honest values of 0.17 to 0.46 between different systems


def guarded(second, steady):
    """The receiver's numbers without anything that a dishonest second hospital can use. second: likeness, usual likeness
    and likeness to another pattern. The second hospital's word on how steady its own hint is no longer counts, and
    however poor its hints for the shared findings are, the usual likeness does not go below a floor."""
    return [second[0] * max(steady, 0.5) ** 0.5, max(second[1], LEAST_USUAL), second[2]]


def most_spoiled(second, steady):
    """The guarded numbers when the second hospital makes its hints for the shared findings worthless on purpose."""
    like, _, near = guarded(second, steady)
    return [like, LEAST_USUAL, near]


ONE_SYSTEM = 0.5  # usual likeness from which two hospitals count as one system, halfway between both on practice hints


def rule_for(usual_likeness):
    """Hospitals that see alike keep the same-source rule, which was made for them. The gap decides, not a name."""
    return "one system" if usual_likeness >= ONE_SYSTEM else "different systems"


def least_limit(scores, weight, share):
    """The lowest limit that at most `share` of the weighted scores reach."""
    order = np.argsort(-scores)
    return np.nextafter(scores[order][np.searchsorted(np.cumsum(weight[order]), share)], np.inf)


class GapConfirmer:
    """Judges both voices against the gap between the two hospitals. Learned on public findings only.

    Each voice has two limits: from the upper one on it says yes, below the lower one it says no. Two yes accept the
    hint and two no reject it. Everything else stays in doubt, and a third hospital can be asked.
    """

    def fit(self, first, second, genuine, weight, alone=0.05, together=0.03, refuse=0.05, spoiled=None):
        """first and second: the numbers of both voices, one row for each practice hint, the gap included.

        The limits follow from the wrong hints: at most `alone` of them get a yes from the receiver, so that a dishonest
        second hospital gains little, and at most `together` get both. `refuse` is the share of genuine hints below the
        lower limit of each voice. spoiled: the receiver's numbers under `most_spoiled`; `alone` then holds for them too.
        """
        genuine, weight = np.asarray(genuine, bool), np.asarray(weight, float)
        self.models, scores = [], []
        for x in (np.asarray(first, float), np.asarray(second, float)):
            mean, sd = x.mean(0), x.std(0) + 1e-9
            model = LogisticRegression(max_iter=2000).fit((x - mean) / sd, genuine, sample_weight=weight)
            self.models.append((mean, sd, model))
            scores.append(model.decision_function((x - mean) / sd))
        wrong = weight[~genuine] / weight[~genuine].sum()
        s1, s2 = (s[~genuine] for s in scores)
        limit2 = least_limit(s2, wrong, alone)
        for q in np.linspace(0.02, 0.8, 79):
            limit1 = np.quantile(scores[0][genuine], q)
            if wrong[(s1 >= limit1) & (s2 >= limit2)].sum() <= together:
                break
        if spoiled is not None:
            mean, sd, model = self.models[1]
            s = model.decision_function((np.asarray(spoiled, float) - mean) / sd)[~genuine]
            limit2 = max(limit2, least_limit(s, wrong, alone))
        self.yes = float(limit1), float(limit2)
        self.no = tuple(float(min(y, np.quantile(s[genuine], refuse))) for y, s in zip(self.yes, scores))
        return self

    def voices(self, first, second):
        """1 for yes, -1 for no and 0 for in between, for each voice."""
        out = []
        for x, (mean, sd, model), yes, no in zip((first, second), self.models, self.yes, self.no):
            s = float(model.decision_function([(np.asarray(x, float) - mean) / sd])[0])
            out.append(1 if s >= yes else -1 if s < no else 0)
        return tuple(out)


def settled(voices):
    """The answer after one second hospital."""
    return "accept" if min(voices) == 1 else "reject" if max(voices) == -1 else "in doubt"


def settled_by_third(first, second):
    """After a doubt, another hospital is asked in the same way. Three of the four voices settle the hint."""
    both = (*first, *second)
    return "accept" if both.count(1) >= 3 else "reject" if both.count(-1) >= 3 else "in doubt"
