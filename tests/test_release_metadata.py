"""Release tag and distribution version are distinct but aligned."""
import unittest
from datetime import date

import sda


class ReleaseMetadataTests(unittest.TestCase):
    def test_stable_tag_and_public_version_agree(self):
        year, month, day, channel = sda.__release_tag__.split(".")
        self.assertRegex(sda.__release_tag__, r"^\d{4}\.\d{2}\.\d{2}\.stable$")
        self.assertEqual(channel, "stable")
        release_date = date(int(year), int(month), int(day))
        self.assertEqual(sda.__version__, ".".join(
            str(n) for n in (release_date.year, release_date.month, release_date.day)
        ))


if __name__ == "__main__":
    unittest.main()
