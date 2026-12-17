"""Mamdani rule base, written as readable text and parsed into data objects.

Rule syntax (one rule per string)::

    IF <var> is [not] <term> [AND <var> is [not] <term> ...] THEN <upshift|maintain|downshift>

Variables are the five fuzzy inputs (short aliases below).  ``not`` uses the standard
complement 1 - mu.  AND is the minimum.  A variable that is not mentioned is "don't care".
Keeping the rules as data (not scattered ``if`` statements) lets tests, plots and the
report enumerate and explain them.

Design intent (the *demand* variable is the neural-network estimate):

* The gearbox is automatic and there is NO engine braking in this simulator, so the rule
  base never downshifts merely because the road is downhill.
* Braking suppresses upshifts: every upshift rule requires ``brake is low`` (fully true up to
  5 % pedal, fully false from 20 %).  While braking with the engine at low RPM the rule base
  requests a downshift (D05/D06), so the gearbox steps down 5-4-3-2-1 as the car slows and is in
  a suitable gear when it stops or re-accelerates.  This is NOT engine braking (the simulator
  has none).  The safety layer paces these downshifts gear by gear (``coast_downshift_max_rpm``)
  because the fuzzy controller has no gear input - see README, design decision 1.
* Uphill + heavy load inhibits upshifts: every upshift rule carries the marker ``@NUH`` ("not
  uphill-and-heavy"), which expands into two rules, one with ``load is not heavy`` and one
  with ``gradient is not uphill``.  Under max-aggregation this is exactly
  max(1-heavy, 1-uphill) = 1 - min(heavy, uphill) = NOT(uphill AND heavy).
* Uphill + heavy load prefers Maintain, or Downshift when RPM is low.
* Rules are unweighted.  An implicit ELSE rule (see inference.py) adds Maintain with strength
  1 - max(other rule strengths), so uncovered combinations safely resolve to Maintain.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from src.utils.config import FUZZY_INPUT_NAMES, FUZZY_OUTPUT_TERMS, FuzzyConfig

ALIASES = {
    "demand": "driver_demand",
    "rpm": "engine_rpm",
    "load": "engine_load",
    "gradient": "road_gradient",
    "brake": "brake_pressure",
}

_CLAUSE = re.compile(r"^(?P<var>\w+)\s+is\s+(?P<neg>not\s+)?(?P<term>\w+)$", re.IGNORECASE)
_RULE = re.compile(r"^IF\s+(?P<ante>.+?)\s+THEN\s+(?P<cons>\w+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Condition:
    variable: str
    term: str
    negated: bool = False


@dataclass(frozen=True)
class Rule:
    rule_id: str
    conditions: Tuple[Condition, ...]
    consequent: str
    text: str

    def describe(self) -> str:
        return f"{self.rule_id}: {self.text}"


def parse_rule(rule_id: str, text: str) -> Rule:
    m = _RULE.match(text.strip())
    if not m:
        raise ValueError(f"{rule_id}: cannot parse rule {text!r}")
    conditions = []
    for clause in re.split(r"\s+AND\s+", m.group("ante"), flags=re.IGNORECASE):
        c = _CLAUSE.match(clause.strip())
        if not c:
            raise ValueError(f"{rule_id}: cannot parse clause {clause!r}")
        var = ALIASES.get(c.group("var").lower(), c.group("var").lower())
        conditions.append(Condition(var, c.group("term").lower(), bool(c.group("neg"))))
    return Rule(rule_id, tuple(conditions), m.group("cons").lower(), text.strip())


# --------------------------------------------------------------------------- #
# The rule base.  Edit here (or build a custom list and pass it to FuzzyController).
# --------------------------------------------------------------------------- #
RULE_TEXTS: List[Tuple[str, str]] = [
    # ---- Upshift: driver wants little/moderate acceleration, or engine is revving high ---
    # Every upshift rule needs "brake is low": any real braking suppresses upshifts.
    ("U01", "IF demand is low AND rpm is high AND brake is low AND @NUH THEN upshift"),
    ("U02", "IF demand is low AND rpm is medium AND load is light AND brake is low AND @NUH THEN upshift"),
    ("U03", "IF demand is medium AND rpm is high AND brake is low AND @NUH THEN upshift"),
    # Near the rev limit, shift up even on high demand (safety layer checks post-shift RPM).
    ("U04", "IF demand is high AND rpm is high AND brake is low AND @NUH THEN upshift"),
    # Downhill coasting at low demand: gravity supplies the power, so economy shift is fine.
    ("U05", "IF demand is low AND rpm is medium AND gradient is downhill AND brake is low AND @NUH THEN upshift"),

    # ---- Maintain -------------------------------------------------------------------------
    ("M01", "IF demand is medium AND rpm is medium THEN maintain"),
    ("M02", "IF demand is low AND rpm is low AND brake is low THEN maintain"),
    ("M03", "IF demand is medium AND rpm is low AND load is not heavy AND gradient is not uphill THEN maintain"),
    ("M04", "IF demand is high AND rpm is medium AND load is heavy THEN maintain"),
    ("M05", "IF demand is high AND rpm is medium AND load is not heavy THEN maintain"),
    ("M06", "IF demand is low AND rpm is medium AND load is medium THEN maintain"),
    ("M07", "IF demand is low AND rpm is medium AND load is heavy THEN maintain"),
    # Braking: never upshift; hold gear while the engine is in a normal range.
    ("M08", "IF brake is not low AND rpm is medium THEN maintain"),
    ("M09", "IF brake is not low AND rpm is high THEN maintain"),
    # Uphill + heavy load: inhibit upshift, hold gear unless RPM is low (see D rules).
    ("M10", "IF gradient is uphill AND load is heavy AND rpm is medium THEN maintain"),
    ("M11", "IF gradient is uphill AND load is heavy AND rpm is high THEN maintain"),

    # ---- Downshift: driver wants acceleration but engine is too slow, or lugging ----------
    ("D01", "IF demand is high AND rpm is low THEN downshift"),
    ("D02", "IF demand is medium AND rpm is low AND load is heavy THEN downshift"),
    ("D03", "IF demand is medium AND rpm is low AND gradient is uphill THEN downshift"),
    ("D04", "IF gradient is uphill AND load is heavy AND rpm is low THEN downshift"),
    # Braking with the engine at low revs: step down so the car is in a suitable gear as it
    # slows (gradual 5-4-3-2-1 while braking).  This is NOT engine braking - the simulator has
    # none; the safety layer paces the shifts so the lower gear is never over-revved.
    ("D05", "IF brake is high AND rpm is low THEN downshift"),
    ("D06", "IF brake is medium AND rpm is low THEN downshift"),
]


NUH_MARKER = "@NUH"


def build_rules(texts: Iterable[Tuple[str, str]] = None) -> List[Rule]:
    """Parse rule texts, expanding the ``@NUH`` marker into its two equivalent rules."""
    rules: List[Rule] = []
    for rule_id, text in (RULE_TEXTS if texts is None else texts):
        if NUH_MARKER in text:
            for suffix, replacement in (("a", "load is not heavy"), ("b", "gradient is not uphill")):
                rules.append(parse_rule(rule_id + suffix, text.replace(NUH_MARKER, replacement)))
        else:
            rules.append(parse_rule(rule_id, text))
    ids = [r.rule_id for r in rules]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate rule ids in rule base")
    return rules


def validate_rules(rules: Iterable[Rule], config: FuzzyConfig) -> None:
    """Raise ValueError if a rule refers to an unknown variable, term or consequent."""
    for rule in rules:
        if rule.consequent not in FUZZY_OUTPUT_TERMS:
            raise ValueError(f"{rule.rule_id}: unknown consequent {rule.consequent!r}")
        if not rule.conditions:
            raise ValueError(f"{rule.rule_id}: a rule needs at least one condition")
        for cond in rule.conditions:
            if cond.variable not in FUZZY_INPUT_NAMES:
                raise ValueError(f"{rule.rule_id}: unknown variable {cond.variable!r}")
            if cond.term not in config.inputs[cond.variable].terms:
                raise ValueError(f"{rule.rule_id}: variable {cond.variable!r} has no term {cond.term!r}")
