import math
import unittest

from metrics import score


class MetricTests(unittest.TestCase):
    def test_aggregation_and_multitoken_answer(self):
        def predict(sequences):
            for sequence in sequences:
                yield len(sequence) * math.log(2), [token == 0 for token in sequence]

        samples = {
            "wikitext": [([1, 2], 1), ([1, 2], 3)],
            "tinystories": [([1, 2], 2)],
            "blimp": {"pair_group": [([1], [1, 2]), ([2], [1])]},
            "lambada": [([1, 2], [0, 0]), ([1, 0], [1, 0])],
        }
        result = score(samples, predict)
        self.assertEqual(result["wikitext"]["bits_per_byte"], 1)
        self.assertEqual(result["tinystories"]["bits_per_byte"], 1)
        self.assertEqual(result["blimp"]["correct"], 1)
        self.assertEqual(result["lambada"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
