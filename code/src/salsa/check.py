# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Hint check: does an incoming hint make sense, whatever confidence it claims? No labels are needed.

Three questions are asked of the receiver's own images:
1. Agreement. The parts of a true hint (measurements, places, appearance, opinion) point at the same images.
2. Definition. The hint must fit the written definition of the finding it names, and fit it better than the
   definitions of other findings. The definitions are part of the shared vocabulary, agreed before any exchange.
3. Known patterns. A hint that repeats a pattern the receiver already knows under another name is suspicious.

The answer is accept, in doubt or reject. A hint in doubt is not used until a second sender confirms it, or a
local expert has looked at the few images that fit it best. The limits are learned in Phase 0, on public
findings only.
"""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from salsa.reader import _vector

# Written from general radiology definitions, not from data. +1 is higher than usual, -1 lower.
CARDS = {
    "Cardiomegaly": {
        "text": "Enlarged heart: the heart is wide compared with the chest.",
        "measures": {"heart_to_chest_ratio": 1, "heart_area_to_lung_area": 1, "mediastinum_width_ratio": 1}},
    "Effusion": {
        "text": "Fluid around the lung: white, featureless lower outer corner, blunted angle, less visible lung.",
        "measures": {"left_lung_area": -1, "right_lung_area": -1, "left_lung_height": -1, "right_lung_height": -1,
                     "zone_brightness_image_left_lower": 1, "zone_brightness_image_right_lower": 1,
                     "zone_brightness_gap_lower": 1, "peak_thick_pleural_border": 1}},
    "Pneumothorax": {
        "text": "Air around the lung: dark outer and upper area without lung markings, often one side only.",
        "measures": {"zone_brightness_gap_upper": 1, "zone_brightness_gap_middle": 1,
                     "peak_dark_overinflated_lung": 1}},
    "Atelectasis": {
        "text": "Collapsed part of a lung: less lung volume, raised diaphragm, band-like density low down.",
        "measures": {"left_lung_area": -1, "right_lung_area": -1, "diaphragm_level": -1, "left_lung_height": -1,
                     "right_lung_height": -1}},
    "Consolidation": {
        "text": "Airspace filled with fluid or cells: dense white area that hides the vessels.",
        "measures": {"peak_focal_airspace_opacity": 1, "peak_patchy_opacity": 1}},
    "Edema": {
        "text": "Fluid in the lungs: hazy on both sides around the centre, often with a large heart.",
        "measures": {"heart_to_chest_ratio": 1, "zone_brightness_gap_middle": -1, "peak_dense_opacity": 1,
                     "peak_focal_airspace_opacity": 1}},
    "Emphysema": {
        "text": "Overinflated lungs: large, tall, dark lungs, low flat diaphragm, narrow heart.",
        "measures": {"left_lung_area": 1, "right_lung_area": 1, "left_lung_height": 1, "right_lung_height": 1,
                     "lungs_aspect": 1, "diaphragm_level": 1, "heart_to_chest_ratio": -1,
                     "mediastinum_width_ratio": -1}},
    "Fibrosis": {
        "text": "Scarring: fine lines and coarse texture, small lungs, often at the top or the edges.",
        "measures": {"left_lung_area": -1, "right_lung_area": -1, "age": 1, "peak_thick_pleural_border": 1}},
    "Hernia": {
        "text": "Stomach or bowel in the chest: round shape, often with gas, behind the heart low in the centre.",
        "measures": {"age": 1, "mediastinum_width_ratio": 1, "heart_area_to_lung_area": 1}},
    "Infiltration": {
        "text": "Ill-defined patchy density within the lung.",
        "measures": {"peak_focal_airspace_opacity": 1, "peak_dense_opacity": 1}},
    "Mass": {
        "text": "Round density larger than 3 cm.",
        "measures": {"peak_small_round_opacity": 1, "zone_brightness_gap_middle": 1,
                     "zone_brightness_gap_upper": 1}},
    "Nodule": {
        "text": "Small round density up to 3 cm.",
        "measures": {"peak_large_round_opacity": 1}},
    "Pleural_Thickening": {
        "text": "Thick lung lining: a dense line along the outer edge, often at the top.",
        "measures": {"left_lung_area": -1, "right_lung_area": -1, "peak_linear_scarring": 1}},
    "Pneumonia": {
        "text": "Lung infection: patchy or dense white area, usually on one side.",
        "measures": {"peak_dense_opacity": 1, "peak_patchy_opacity": 1, "zone_brightness_gap_lower": 1}},
}


def _similar(view, a, b):
    """How alike two sets of named differences are, from -1 to 1, not counting overlapping fields twice."""
    x, y = view.solve("scalars", a), view.solve("scalars", b)
    return float(a @ y / ((a @ x).sqrt() * (b @ y).sqrt() + 1e-9))


class Checker:
    """Decides whether a hint is believable, and says why not. Learned in Phase 0 on public findings."""

    PAIRS = [("expected_effect", "evidence"), ("expected_effect", "looks"), ("whole", "opinion")]
    NAMES = ["fit to its own definition", "share of other definitions it beats", "closest known pattern under another name"]

    LOOKS = 20  # images shown to a local expert when a hint is in doubt

    def __init__(self):
        self.agreement_limit, self.low, self.high, self.model = 0.0, 0.0, 0.5, None
        self.share, self.floor = 1.0, self.LOOKS

    def look(self, view, hint, scores, known):
        """The evidence for one hint. scores: output of reader.match. known: hints the receiver holds, by finding."""
        name, device = hint["class"]["label"], view.scalars.device
        effect = _vector(hint["expected_effect"], view.scalar_names, device)
        fits = {}
        for finding, card in CARDS.items():
            signs = _vector(card["measures"], view.scalar_names, device)
            fits[finding] = _similar(view, effect, signs) if signs.any() else 0.0
        others = [v for n, v in fits.items() if n != name]
        alike = {n: _similar(view, effect, _vector(h["expected_effect"], view.scalar_names, device))
                 for n, h in known.items() if n != name}
        nearest = max(alike, key=alike.get) if alike else None
        agreement = [float(np.nan_to_num(spearmanr(scores[a].cpu(), scores[b].cpu())[0]))
                     for a, b in self.PAIRS if a in scores and b in scores]
        return {"agreement": agreement, "nearest known pattern": nearest,
                "evidence for the name": [fits.get(name, 0.0), float(np.mean([v < fits.get(name, 0.0) for v in others])),
                         max(0.0, alike[nearest]) if nearest else 0.0]}

    def fit(self, looks, genuine, wrong_content, yes, claimed, keep=0.97, steady=0.99, wrong=0.10):
        """Learns the limits from practice hints.

        `steady` of the genuine hints pass each agreement limit and `keep` of them the name limit. At most `wrong` of the hints with wrong content are
        accepted at once, and at most `wrong` of those in doubt after the expert's look. `yes` counts the images
        the expert confirmed, `claimed` the number the sender said to expect.
        """
        genuine, wrong_content = np.asarray(genuine, bool), np.asarray(wrong_content, bool)
        yes, claimed = np.asarray(yes), np.asarray(claimed)
        agreement, x = np.array([v["agreement"] for v in looks]), np.array([v["evidence for the name"] for v in looks])
        self.agreement_limit = np.quantile(agreement[genuine], 1 - steady, axis=0)
        use = genuine | wrong_content
        self.mean, self.sd = x[use].mean(0), x[use].std(0)
        self.model = LogisticRegression(class_weight="balanced").fit((x[use] - self.mean) / self.sd, genuine[use])
        score = np.array([self.name_score(v) for v in looks])
        self.low = float(np.quantile(score[genuine], 1 - keep))
        self.high = max(self.low, float(np.quantile(score[wrong_content], 1 - wrong)))
        doubt = (score >= self.low) & (score < self.high)
        best = (-1.0,)
        for share in np.arange(0.3, 1.01, 0.1):
            for floor in range(1, self.LOOKS // 2 + 1):
                passed = (yes >= floor) & (yes >= share * claimed)
                if passed[wrong_content & doubt].mean() <= wrong and passed[genuine & doubt].mean() > best[0]:
                    best = (passed[genuine & doubt].mean(), share, floor)
        if len(best) > 1:
            self.share, self.floor = float(best[1]), int(best[2])
        return self

    def name_score(self, look):
        return float(self.model.predict_proba([(np.array(look["evidence for the name"]) - self.mean) / self.sd])[0, 1])

    def __call__(self, look):
        """(accept, in doubt or reject, reason)."""
        if np.any(np.asarray(look["agreement"]) < self.agreement_limit):
            return "reject", "its parts point at different images"
        score = self.name_score(look)
        if score >= self.high:
            return "accept", "it fits the definition of its name"
        near = f"the nearest known pattern is {look['nearest known pattern']}"
        if score < self.low:
            return "reject", f"it does not fit the definition of its name, {near}"
        return "in doubt", f"it fits the definition of its name only partly, {near}"

    def after_look(self, yes, claimed):
        """A hint in doubt is accepted when the expert confirms enough of the images, given what the sender claimed."""
        return "accept" if yes >= self.floor and yes >= self.share * claimed else "reject"
