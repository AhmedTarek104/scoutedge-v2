import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import squad_analysis


class Squad(unittest.TestCase):
    def test_script_reads_the_squad_file(self):
        result = squad_analysis.analyze_squad()
        self.assertEqual(result["squad_size"], len(squad_analysis.load_squad()))
        self.assertTrue(result["foreign_ok"])


if __name__ == "__main__":
    unittest.main()
