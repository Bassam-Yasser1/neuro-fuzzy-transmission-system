"""Mamdani inference engine: fuzzify -> evaluate rules -> aggregate -> centroid defuzzify.

* AND = minimum, NOT = 1 - mu, implication = minimum (clip), aggregation = maximum.
* Defuzzification = centroid of the aggregated output set, sampled on a fixed grid
  (``defuzzification.samples`` points, config/fuzzy_controller.json).
* An implicit ELSE rule adds *Maintain* with strength ``1 - max(other strengths)`` so inputs
  that no rule covers resolve to Maintain.  If the aggregated area is zero the score is 0.
* The driving-mode bias (Eco +, Normal 0, Sport -) is added to the defuzzified score and the
  result clipped to the output range.  The same pipeline is used in every mode.  An optional
  ``extra_bias`` (the hybrid layer's learned driving-style bias) is added the same way.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.fuzzy.membership import MembershipFunction
from src.fuzzy.rules import Rule, build_rules, validate_rules
from src.utils.config import (DRIVING_MODES, FUZZY_INPUT_NAMES, FUZZY_OUTPUT_TERMS,
                              FuzzyConfig, load_fuzzy_config)

ELSE_RULE_ID = "ELSE"
_MIN_AREA = 1e-9


class ShiftRequest(IntEnum):
    """Requested gear change, as decided from the shift score (before the safety layer)."""
    DOWNSHIFT = -1
    MAINTAIN = 0
    UPSHIFT = 1

# holds the output of the inference
@dataclass
class FuzzyResult:
    score: float                      # final shift score incl. mode bias, -100..100
    raw_score: float                  # centroid before the mode bias
    action: ShiftRequest
    mode: str
    inputs: Dict[str, float]          # crisp inputs after clamping to their ranges
    memberships: Dict[str, Dict[str, float]]
    firing: Dict[str, float]          # rule id -> firing strength (incl. ELSE)
    output_strength: Dict[str, float]  # output term -> max firing strength
    area: float                       # area of the aggregated output set
    zero_area: bool = False
    aggregated: Optional[np.ndarray] = field(default=None, repr=False)

    def top_rules(self, n: int = 5) -> List[tuple]:
        return sorted(((k, v) for k, v in self.firing.items() if v > 0), key=lambda kv: -kv[1])[:n]


class FuzzyController:
    def __init__(self, config: Optional[FuzzyConfig] = None, rules: Optional[Sequence[Rule]] = None,
                 mode: str = "normal") -> None:
        self.config = config or load_fuzzy_config()
        self.rules: List[Rule] = list(rules) if rules is not None else build_rules()
        validate_rules(self.rules, self.config)
        self._mf = {name: {t: MembershipFunction(s) for t, s in var.terms.items()}
                    for name, var in self.config.inputs.items()}
        out = self.config.output
        self._out_lo, self._out_hi = out.lower, out.upper
        self._grid = np.linspace(out.lower, out.upper, self.config.defuzzification_samples)
        self._out_mu = {t: MembershipFunction(s)(self._grid) for t, s in out.terms.items()}
        self.set_mode(mode)

    # ------------------------------------------------------------------ mode
    def set_mode(self, mode: str) -> None:
        if mode not in DRIVING_MODES:
            raise ValueError(f"unknown driving mode {mode!r}; expected one of {DRIVING_MODES}")
        self.mode = mode

    # -------------------------------------------------------------- decisions
    def classify(self, score: float) -> ShiftRequest:
        """Score -> request: > upshift_above up, < downshift_below down, else maintain."""
        if score > self.config.upshift_above:
            return ShiftRequest.UPSHIFT
        if score < self.config.downshift_below:
            return ShiftRequest.DOWNSHIFT
        return ShiftRequest.MAINTAIN

    # -------------------------------------------------------------- inference
    # cleans the data before the fuzzification
    def _clean_inputs(self, values: Dict[str, float]) -> Dict[str, float]:
        cleaned = {}
        for name in FUZZY_INPUT_NAMES:
            v = values[name]
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(f"fuzzy input {name!r} must be a finite number, got {v!r}")
            var = self.config.inputs[name]
            cleaned[name] = min(max(float(v), var.lower), var.upper)
        return cleaned


    def fuzzify(self, inputs: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        return {name: {t: mf.degree(inputs[name]) for t, mf in terms.items()}
                for name, terms in self._mf.items()}

#   for mamdani inference and min, max, ....
    def _rule_strength(self, rule: Rule, memberships: Dict[str, Dict[str, float]]) -> float:
        strength = 1.0
        for c in rule.conditions:
            mu = memberships[c.variable][c.term]
            strength = min(strength, 1.0 - mu if c.negated else mu)
        return strength


    def evaluate_detailed(self, driver_demand: float, engine_rpm: float, engine_load: float,
                          road_gradient: float, brake_pressure: float,
                          driving_mode: Optional[str] = None, extra_bias: float = 0.0) -> FuzzyResult:
#       selects the mode
        mode = self.mode if driving_mode is None else driving_mode
        if mode not in DRIVING_MODES:
            raise ValueError(f"unknown driving mode {mode!r}; expected one of {DRIVING_MODES}")

#       gets the inputs
        inputs = self._clean_inputs({
            "driver_demand": driver_demand, "engine_rpm": engine_rpm, "engine_load": engine_load,
            "road_gradient": road_gradient, "brake_pressure": brake_pressure,
        })

#       applies the fuzzification
        memberships = self.fuzzify(inputs)

        firing = {r.rule_id: self._rule_strength(r, memberships) for r in self.rules}
        firing[ELSE_RULE_ID] = 1.0 - max(firing.values(), default=0.0)

        strengths = {t: 0.0 for t in FUZZY_OUTPUT_TERMS}
        for r in self.rules:
            strengths[r.consequent] = max(strengths[r.consequent], firing[r.rule_id])
        strengths["maintain"] = max(strengths["maintain"], firing[ELSE_RULE_ID])

        aggregated = np.zeros_like(self._grid)
        for term, s in strengths.items():
            if s > 0.0:
                aggregated = np.maximum(aggregated, np.minimum(s, self._out_mu[term]))
        dx = (self._out_hi - self._out_lo) / (len(self._grid) - 1)
        area = float(np.sum(aggregated) * dx)

        if area <= _MIN_AREA:
            raw = 0.0
            score, zero_area = 0.0, True
        else:
            raw = float(np.sum(self._grid * aggregated) / np.sum(aggregated))
            bias = self.config.mode_shift_bias[mode] + float(extra_bias)
            score = min(max(raw + bias, self._out_lo), self._out_hi) + 0.0
            raw += 0.0  # normalise -0.0
            zero_area = False
        return FuzzyResult(score=score, raw_score=raw, action=self.classify(score), mode=mode,
                           inputs=inputs, memberships=memberships, firing=firing,
                           output_strength=strengths, area=area, zero_area=zero_area,
                           aggregated=aggregated)

    def evaluate(self, driver_demand: float, engine_rpm: float, engine_load: float,
                 road_gradient: float, brake_pressure: float,
                 driving_mode: Optional[str] = None, extra_bias: float = 0.0) -> float:
        """Shift score in -100..+100 (the interface used by the hybrid controller)."""
        return self.evaluate_detailed(driver_demand, engine_rpm, engine_load, road_gradient,
                                      brake_pressure, driving_mode, extra_bias).score
