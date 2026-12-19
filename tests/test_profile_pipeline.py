"""Profile dimensions must survive preparation, Q4 export, and native loading."""
import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "trainer"))

from config import KhoaiConfig  # noqa: E402
from data import prepare_corpus  # noqa: E402
from model.architecture import KhoaiLM  # noqa: E402
from model.quantize_q4 import export_to_bin  # noqa: E402
from scripts.verify_parity import verify_artifacts  # noqa: E402


class ProfilePipelineTest(unittest.TestCase):
    def test_invalid_dimensions(self):
        config = KhoaiConfig.from_profile("cmd")
        for changed in ({"n_heads": 5}, {"n_kv_heads": 5}, {"d_ff": 33},
                        {"d_model": 33}, {"vocab_size": 65536}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                replace(config, **changed).pack_header()

    def test_modified_cmd_profile_reaches_native_loader(self):
        original = KhoaiConfig.from_profile.__func__

        def modified(cls, profile="dev"):
            config = original(cls, profile)
            if profile == "cmd":
                config = replace(config, vocab_size=544, d_model=32, n_layers=1,
                                 n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=64)
            config.validate()
            return config

        with tempfile.TemporaryDirectory(prefix="khoai_profile_test_") as directory, \
                patch.object(KhoaiConfig, "from_profile", classmethod(modified)):
            root = Path(directory)
            processed = root / "processed"
            models = root / "model"
            tokenizer = root / "tokenizer.json"
            records = root / "records.jsonl"
            records.write_text("\n".join(json.dumps(row) for row in (
                {"user": "list files", "assistant": "[CMD] ls"},
                {"user": "show directory", "assistant": "[CMD] pwd"},
            )) + "\n")
            with patch.object(prepare_corpus, "PROCESSED_PATH", processed), \
                    patch.object(prepare_corpus, "MODEL_PATH", models), \
                    patch.object(prepare_corpus, "TOKENIZER_JSON_PATH", tokenizer):
                prepare_corpus.build_dataset([records], "cmd", False)

            config = KhoaiConfig.from_profile("cmd")
            metadata = processed / "config.json"
            vocab = models / "vocab.bin"
            model = models / "cmd.bin"
            self.assertEqual(KhoaiConfig.load_metadata(metadata, "cmd"), config)
            self.assertEqual(struct.unpack("<II", vocab.read_bytes()[:8])[1], config.vocab_size)
            self.assertEqual((processed / "sft_x.bin").stat().st_size, 4 * config.max_seq_len)

            export_to_bin(KhoaiLM(config), str(model), metadata, vocab, "cmd")
            self.assertEqual(model.read_bytes()[:64], config.pack_header())
            verify_artifacts("cmd", metadata, model, vocab)

            library = ctypes.CDLL(os.environ.get("KHOAI_TEST_LIBRARY",
                                                str(ROOT / "build/libkhoaillm.so")))
            library.khoai_engine_create.argtypes = [ctypes.c_size_t]
            library.khoai_engine_create.restype = ctypes.c_void_p
            library.khoai_load_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            library.khoai_engine_free.argtypes = [ctypes.c_void_p]
            engine = library.khoai_engine_create(16 * 1024 * 1024)
            self.assertTrue(engine)
            try:
                self.assertEqual(library.khoai_load_model(engine, str(model).encode(), str(vocab).encode()), 0)
            finally:
                library.khoai_engine_free(engine)

            damaged = root / "wrong_model.bin"
            damaged.write_bytes(config.pack_header()[:8] + struct.pack("<I", config.vocab_size + 1)
                                + model.read_bytes()[12:])
            with self.assertRaisesRegex(ValueError, "KHOA header"):
                verify_artifacts("cmd", metadata, damaged, vocab)
            wrong_vocab = root / "wrong_vocab.bin"
            wrong_vocab.write_bytes(vocab.read_bytes()[:4] + struct.pack("<I", config.vocab_size + 1)
                                    + vocab.read_bytes()[8:])
            with self.assertRaisesRegex(ValueError, "KVOC header"):
                verify_artifacts("cmd", metadata, model, wrong_vocab)
            with self.assertRaisesRegex(ValueError, "profile changed"):
                patch_data = json.loads(metadata.read_text())
                patch_data["config"]["max_seq_len"] += 1
                metadata.write_text(json.dumps(patch_data))
                verify_artifacts("cmd", metadata, model, vocab)


if __name__ == "__main__":
    unittest.main()
