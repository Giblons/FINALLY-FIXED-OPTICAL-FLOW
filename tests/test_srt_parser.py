import os
import unittest
import tempfile
from vision_pipeline.srt_parser import SRTTelemetrySource, SRTEntry

class TestSRTTelemetrySource(unittest.TestCase):
    def test_srt_parsing_and_interpolation(self):
        # Create a mock SRT file
        srt_content = """1
00:00:01,000 --> 00:00:02,000
LAT 23.4506876  LON 120.2862119
ALT(MSL) 14.5m  REL 7.4m
PITCH +1.1  ROLL -1.9  HDG 279

2
00:00:03,000 --> 00:00:04,000
LAT 23.4508876  LON 120.2864119
ALT(MSL) 16.5m  REL 9.4m
PITCH +2.1  ROLL -0.9  HDG 289
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.srt', delete=False, encoding='utf-8') as f:
            f.write(srt_content)
            temp_path = f.name

        try:
            source = SRTTelemetrySource(temp_path)
            self.assertEqual(len(source.entries), 2)

            # Test exact timestamp (matches entry 1 at center of time block, 1500 ms)
            entry1 = source.get(1500.0)
            self.assertIsNotNone(entry1)
            self.assertAlmostEqual(entry1.lat, 23.4506876)
            self.assertAlmostEqual(entry1.lon, 120.2862119)
            self.assertAlmostEqual(entry1.rel_alt, 7.4)
            self.assertAlmostEqual(entry1.msl_alt, 14.5)

            # Test interpolation (halfway between 1500 ms and 3500 ms is 2500 ms)
            interp = source.get(2500.0)
            self.assertIsNotNone(interp)
            self.assertAlmostEqual(interp.lat, 23.4507876)
            self.assertAlmostEqual(interp.lon, 120.2863119)
            self.assertAlmostEqual(interp.rel_alt, 8.4)
            self.assertAlmostEqual(interp.msl_alt, 15.5)
            self.assertAlmostEqual(interp.alt_m, 8.4)
            self.assertEqual(interp.source, "SRT")

        finally:
            os.remove(temp_path)

    def test_get_block_by_index(self):
        srt_content = """1
00:00:01,000 --> 00:00:02,000
LAT 23.4506876  LON 120.2862119
ALT(MSL) 14.5m  REL 7.4m
PITCH +1.1  ROLL -1.9  HDG 279

2
00:00:03,000 --> 00:00:04,000
LAT 23.4508876  LON 120.2864119
ALT(MSL) 16.5m  REL 9.4m
PITCH +2.1  ROLL -0.9  HDG 289

3
00:00:05,000 --> 00:00:06,000
LAT 23.4510876  LON 120.2866119
ALT(MSL) 18.5m  REL 11.4m
PITCH +3.1  ROLL +0.9  HDG 299
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.srt', delete=False, encoding='utf-8') as f:
            f.write(srt_content)
            temp_path = f.name

        try:
            source = SRTTelemetrySource(temp_path)
            self.assertEqual(len(source.entries), 3)

            b1 = source.get_block_by_index(1)
            self.assertIsNotNone(b1)
            self.assertAlmostEqual(b1.lat, 23.4506876)
            self.assertAlmostEqual(b1.lon, 120.2862119)
            self.assertAlmostEqual(b1.rel_alt, 7.4)
            self.assertAlmostEqual(b1.start_ms, 1000.0)
            self.assertAlmostEqual(b1.end_ms, 2000.0)

            b2 = source.get_block_by_index(2)
            self.assertIsNotNone(b2)
            self.assertAlmostEqual(b2.lat, 23.4508876)

            b_none = source.get_block_by_index(0)
            self.assertIsNone(b_none)
            b_none = source.get_block_by_index(4)
            self.assertIsNone(b_none)
        finally:
            os.remove(temp_path)

if __name__ == '__main__':
    unittest.main()
