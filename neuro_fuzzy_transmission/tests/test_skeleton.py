"""Checks that the project skeleton required by the specification exists."""
import unittest

from src.utils import paths

PACKAGES = ["app", "ui", "simulation", "neural_network", "fuzzy", "hybrid", "audio", "evaluation", "utils"]
DIRS = ["config", "assets/images", "assets/audio", "assets/fonts",
        "data/generated", "data/processed", "data/models", "scripts", "tests", "outputs"]
FILES = ["README.md", "requirements.txt", "src/main.py",
         "scripts/generate_dataset.py", "scripts/train_nn.py",
         "scripts/evaluate_nn.py", "scripts/run_automated_evaluation.py"]


class SkeletonTests(unittest.TestCase):
    def test_source_packages_exist_and_are_importable(self):
        root = paths.PROJECT_ROOT
        self.assertTrue((root / "src" / "__init__.py").is_file())
        for pkg in PACKAGES:
            self.assertTrue((root / "src" / pkg / "__init__.py").is_file(), pkg)

    def test_required_directories_exist(self):
        for d in DIRS:
            self.assertTrue((paths.PROJECT_ROOT / d).is_dir(), d)

    def test_required_files_exist(self):
        for f in FILES:
            self.assertTrue((paths.PROJECT_ROOT / f).is_file(), f)

    def test_requirements_list_core_libraries_only(self):
        text = (paths.PROJECT_ROOT / "requirements.txt").read_text().lower()
        for lib in ("numpy", "pygame", "matplotlib"):
            self.assertIn(lib, text)
        for forbidden in ("tensorflow", "keras", "torch", "scikit-learn", "sklearn"):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
