"""Check every experiment preset without loading the GPU runtime."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ConfigTest(unittest.TestCase):
    def test_presets(self):
        outputs = set()
        for folder, dataset in [("vaihingen", "vai"), ("potsdam", "potsdam")]:
            paths = sorted((ROOT / "configs" / folder).glob("*.json"))
            self.assertEqual([p.stem for p in paths], ["boundary_aware_pyramid_mamba"])
            paths += sorted((ROOT / "ablations/configs" / folder).glob("*.json"))
            for path in paths:
                command = [sys.executable, str(ROOT / "tools/train.py"), str(path), "--dry-run"]
                cfg = json.loads(subprocess.check_output(command))
                self.assertEqual(cfg["dataset"], dataset)
                self.assertEqual(cfg["variant"], path.stem)
                self.assertNotIn(cfg["output"], outputs)
                outputs.add(cfg["output"])


if __name__ == "__main__":
    unittest.main()
