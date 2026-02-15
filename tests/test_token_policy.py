import unittest

from app.token_policy import classify_compression_level, compute_budget


class TokenPolicyTest(unittest.TestCase):
    def test_budget(self) -> None:
        budget = compute_budget(context_limit=10000, output_reserve_ratio=0.15, min_output_reserve=1024)
        self.assertEqual(budget.output_reserve, 1500)
        self.assertEqual(budget.input_budget, 8500)

    def test_classification(self) -> None:
        thresholds = {"soft": 0.35, "medium": 0.55, "hard": 0.75, "emergency": 0.85}
        self.assertEqual(classify_compression_level(100, 1000, thresholds), "none")
        self.assertEqual(classify_compression_level(350, 1000, thresholds), "soft")
        self.assertEqual(classify_compression_level(560, 1000, thresholds), "medium")
        self.assertEqual(classify_compression_level(760, 1000, thresholds), "hard")
        self.assertEqual(classify_compression_level(900, 1000, thresholds), "emergency")


if __name__ == "__main__":
    unittest.main()

