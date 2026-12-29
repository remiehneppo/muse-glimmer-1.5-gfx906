import unittest

from tools.profile_p18 import schedule, summarize


class ProfileTest(unittest.TestCase):
    def test_schedule(self):
        for mode, short, size in (
            ("pp", True, 525),
            ("pp", False, 538),
            ("tg", False, 629),
            ("tg", True, 629),
        ):
            kernels = list(schedule(mode, short))
            self.assertEqual(len(kernels), size)
            rows = [
                {
                    "Dispatch_Id": i,
                    "Kernel_Name": "muse::" + name,
                    "Scratch_Size": 0,
                    "VGPR_Count": 64,
                    "LDS_Block_Size": 0,
                    "Start_Timestamp": 0,
                    "End_Timestamp": 1000,
                }
                for i, (_, name) in enumerate(kernels)
            ]
            result = summarize([rows, rows], mode, short)
            self.assertEqual(result["mean_gpu_ms"], size / 1000)
            self.assertEqual(
                result["stages"]["global_attention"]["launches"],
                13 if size == 525 else 26,
            )
            for bad in (
                rows[:-1],
                rows[::-1],
                [dict(rows[0], Scratch_Size=4), *rows[1:]],
            ):
                with self.assertRaises(ValueError):
                    summarize([bad], mode, short)
