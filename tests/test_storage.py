"""Atomic receipt writes retain the previous result when replacement fails."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from graduate.storage import write_json


class ReceiptStorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="graduate-storage-test-")
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "run" / "result.json"

    def test_complete_replacement_creates_parent_and_removes_temporary_file(self):
        write_json(self.path, {"status": "started"})
        result = {"status": "completed", "optimizer_steps": 2}
        write_json(self.path, result)
        self.assertEqual(json.loads(self.path.read_text()), result)
        self.assertFalse(self.path.with_suffix(".json.tmp").exists())

    def test_failed_flush_preserves_original_and_propagates_error(self):
        write_json(self.path, {"status": "started"})
        original = self.path.read_bytes()
        with patch("graduate.storage.os.fsync", side_effect=OSError("flush failed")):
            with self.assertRaisesRegex(OSError, "flush failed"):
                write_json(self.path, {"status": "completed"})
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(self.path.with_suffix(".json.tmp").exists())

    def test_nonfinite_result_does_not_replace_valid_receipt(self):
        write_json(self.path, {"loss": 1.0})
        original = self.path.read_bytes()
        with self.assertRaises(ValueError):
            write_json(self.path, {"loss": float("nan")})
        self.assertEqual(self.path.read_bytes(), original)
        self.assertFalse(self.path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
