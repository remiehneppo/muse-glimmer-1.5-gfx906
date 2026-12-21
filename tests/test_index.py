import csv
import unittest

from tools.index import CSV, read_index, validate


class IndexTest(unittest.TestCase):
    def test_table(self):
        table = read_index()
        self.assertEqual(len(table), 731)
        self.assertEqual(sum(n > 1 for k, n, off, size in table.values()), 418)

    def test_reject(self):
        with CSV.open() as f:
            rows = list(csv.reader(f))[1:]
        for i, v in enumerate([rows[1][0], "F32", "128", "2", str(2**64), "-1"]):
            bad = rows[0].copy()
            bad[i] = v
            with self.assertRaises(ValueError):
                validate([bad] + rows[1:])
        for bad in [rows[:-1], rows + rows[-1:], rows[::-1]]:
            with self.assertRaises(ValueError):
                validate(bad)
