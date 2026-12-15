"""Engine audio manager (synthesised fallback when no recordings are present)."""
from src.audio.engine_audio import AudioManager, synthesize_engine_loop

__all__ = ["AudioManager", "synthesize_engine_loop"]
