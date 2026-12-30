"""The package ships copies of the V3 license bundle (pyproject license-files); keep them identical to the source."""
import os
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V3 = os.path.dirname(HERE)


class LicenseBundleTest(unittest.TestCase):
    def test_copies_match_the_v3_bundle(self):
        for name in ("LICENSE", "NOTICE", "LICENSES/Apache-2.0.txt", "LICENSES/Infinity-Restricted-MIT-1.0.txt"):
            with open(os.path.join(HERE, name), "rb") as copy, open(os.path.join(V3, name), "rb") as source:
                self.assertEqual(copy.read(), source.read(), name)
        self.assertTrue(os.path.exists(os.path.join(HERE, "THIRD_PARTY_NOTICES.md")))


if __name__ == "__main__":
    unittest.main()
