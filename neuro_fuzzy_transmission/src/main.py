"""Application entry point: ``python src/main.py`` launches the Pygame driving simulator.

Options:  --headless   run with SDL's dummy video/audio drivers (smoke tests, CI)
          --frames N   stop after N frames (with --headless; default: run until Exit)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_app_config, load_fuzzy_config, load_hybrid_config, load_vehicle_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="dummy video/audio drivers (no window)")
    ap.add_argument("--frames", type=int, default=0, help="with --headless: number of frames to run")
    args = ap.parse_args(argv)

    # Fail fast on invalid configuration before opening a window.
    load_vehicle_config()
    load_fuzzy_config()
    load_hybrid_config()
    config = load_app_config()

    from src.app.application import App  # noqa: E402  (imports pygame)
    app = App(config, headless=args.headless)
    if args.headless and args.frames > 0:
        try:
            for _ in range(args.frames):
                app.step_frame(1 / 60)
        finally:
            app.shutdown()
        return 0
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
