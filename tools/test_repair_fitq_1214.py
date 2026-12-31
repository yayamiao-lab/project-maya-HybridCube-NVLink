"""Offline regression for tools/ds4/repair_fitq_1214.py."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools.ds4 import repair_fitq_1214 as repair


class RepairTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pack, self.out = root / "original", root / "fixed"
        self.pack.mkdir()
        self.model = root / "model.fitq"
        self.model.write_bytes(b"synthetic model")
        (self.pack / "ds4.txt").write_bytes(f"format fitq\nmodel_dir {root}\n".encode())
        (self.pack / "tensors.txt").write_bytes(b"file 0 model.fitq\nfile 1 tables\n")
        (self.pack / "engram.bin").write_bytes(b"metadata")
        (self.pack / "tokenizer").mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
            (self.pack / "tokenizer" / name).write_bytes(name.encode())

        def index(width):
            def row(name, rot=64):
                return f"f {name} 2 0 2304 5120 1024 {rot} 0.02 32347 0 16 16 4 20 4 24 4 0 0\n"
            other = ("layers.0.ffn.experts.0.w1", "layers.0.ffn.experts.0.w2",
                     "layers.0.ffn.shared_experts.w3", "mtp.0.ffn.experts.0.w3")
            rows = [row(name) for name in other]
            rows.extend(row(f"layers.{layer}.ffn.experts.{expert}.w3", width)
                        for layer in range(40) for expert in range(384))
            return "".join(rows).encode()

        self.original, self.expected = index(64), index(128)
        self.index = self.pack / "fitq.txt"
        self.index.write_bytes(self.original)
        pins = mock.patch.multiple(repair, MODEL_SHA256=hashlib.sha256(self.model.read_bytes()).hexdigest(),
                                   INDEX_SHA256=hashlib.sha256(self.original).hexdigest(),
                                   FIXED_SHA256=hashlib.sha256(self.expected).hexdigest())
        pins.start()
        self.addCleanup(pins.stop)

    def test_separate_pack(self):
        repair.repair(self.pack, self.out)
        self.assertEqual(self.index.read_bytes(), self.original)
        self.assertEqual(self.model.read_bytes(), b"synthetic model")
        self.assertEqual((self.out / "fitq.txt").read_bytes(), self.expected)
        for path in self.pack.rglob("*"):
            if path.is_file() and path != self.index:
                self.assertEqual((self.out / path.relative_to(self.pack)).read_bytes(), path.read_bytes())
        with self.assertRaises(FileExistsError):
            repair.repair(self.pack, self.out)
        with self.assertRaises(ValueError):
            repair.repair(self.out, self.pack.parent / "twice")

    def test_mismatch_writes_nothing(self):
        for pin in ("INDEX_SHA256", "MODEL_SHA256", "FIXED_SHA256"):
            with self.subTest(pin=pin), mock.patch.object(repair, pin, "0" * 64):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    repair.repair(self.pack, self.out)
                self.assertFalse(self.out.exists())

    def test_rebound_file_zero(self):
        (self.pack / "tensors.txt").write_bytes(b"file 0 model.fitq\nfile 0 other.fitq\n")
        with self.assertRaisesRegex(ValueError, "file 0"):
            repair.repair(self.pack, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
