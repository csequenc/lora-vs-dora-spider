import sqlite3
import tempfile
import unittest
from pathlib import Path

from experiment.evaluate import matches, run_sql


class ExecutionTests(unittest.TestCase):
    def test_read_only_and_failures(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "sample")
            folder.mkdir()
            sqlite3.connect(folder / "sample.sqlite").close()
            self.assertTrue(matches(root, "sample", "select 1", "select 1"))
            self.assertFalse(matches(root, "sample", "bad", "select 1"))
            self.assertIsNone(run_sql(root, "sample", "create table t(x)"))
            self.assertIsNone(run_sql(root, "sample", "select * from t"))
            with self.assertRaises(ValueError):
                matches(root, "sample", "bad", "bad")
