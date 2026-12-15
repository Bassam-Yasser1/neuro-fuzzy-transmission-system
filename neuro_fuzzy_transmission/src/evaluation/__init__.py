"""Offline scenario runner, metrics, plots and CSV/JSON export (headless; no Pygame needed)."""
from src.evaluation.metrics import EvalSettings, compute_metrics
from src.evaluation.runner import MODES, run_evaluation, run_scenario
from src.evaluation.scenarios import SCENARIOS, Scenario
from src.evaluation.session import run_session
from src.evaluation.telemetry import SessionRecorder, SessionResult, ShiftEvent

__all__ = ["EvalSettings", "compute_metrics", "MODES", "run_evaluation", "run_scenario",
           "SCENARIOS", "Scenario", "run_session", "SessionRecorder", "SessionResult", "ShiftEvent"]
