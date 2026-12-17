"""Engine audio: recordings (if provided) or a real-time procedural synth, streamed to the Pygame mixer."""
from src.audio.engine_audio import AudioManager
from src.audio.engine_samples import SampleEngine
from src.audio.engine_synth import EngineInput, EngineSynth

__all__ = ["AudioManager", "EngineInput", "EngineSynth", "SampleEngine"]
