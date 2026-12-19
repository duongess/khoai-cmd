#!/usr/bin/env python3
"""Check Python exports against the C ABI's version and binary contracts."""
import argparse
import ctypes
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
from config import KhoaiConfig  # noqa: E402
from data.graph_editor.graph_tool import compile_graph, inspect_graph  # noqa: E402
from model.quantize_q4 import quantize_tensor_q4_0  # noqa: E402
from tokenizer.export_vocab import export_vocab_to_bin  # noqa: E402
from tokenizer.train_bpe import train_tokenizer  # noqa: E402
import torch  # noqa: E402


def verify_artifacts(profile: str, config_path: Path, model_path: Path, vocab_path: Path) -> None:
    """Reject artifacts whose headers differ from the active profile metadata."""
    config = KhoaiConfig.load_metadata(config_path, profile)
    config.validate_vocab_file(vocab_path)
    config.validate_model_file(model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "build" / "libkhoaillm.so")
    parser.add_argument("--profile", choices=KhoaiConfig.PROFILES, default="dev")
    parser.add_argument("--config", type=Path, help="prepared config.json to check")
    parser.add_argument("--model", type=Path, help="exported KHOA model to check")
    parser.add_argument("--vocab", type=Path, help="exported KVOC vocabulary to check")
    args = parser.parse_args()
    if any((args.config, args.model, args.vocab)) and not all((args.config, args.model, args.vocab)):
        parser.error("--config, --model, and --vocab must be supplied together")
    library = ctypes.CDLL(str(args.library.resolve()))
    library.khoai_version.restype = ctypes.c_char_p
    assert library.khoai_version() == b"0.1.0"

    header = KhoaiConfig.from_profile(args.profile).pack_header()
    assert len(header) == 64
    assert struct.unpack_from("<II", header) == (0x4B484F41, 1)
    assert struct.unpack_from("<I", header, 36)[0] == 1
    assert header[40:] == bytes(24)

    values = torch.tensor([1.0, -1.0] * 16)
    block = quantize_tensor_q4_0(values)
    assert len(block) == 18
    scale = struct.unpack_from("<e", block)[0]
    decoded = []
    for byte in block[2:]:
        decoded.extend(((byte & 15) - 8, (byte >> 4) - 8))
    assert max(abs(actual * scale - expected) for actual, expected in zip(decoded, values)) < 0.15

    with tempfile.TemporaryDirectory(prefix="khoai_parity_") as temp:
        temp = Path(temp)
        tokenizer_json = temp / "tokenizer.json"
        vocabulary = temp / "vocab.bin"
        train_tokenizer([str(ROOT / "data/sample/sample_corpus.jsonl")],
                        str(tokenizer_json), vocab_size=128)
        export_vocab_to_bin(str(tokenizer_json), str(vocabulary), expected_vocab_size=128)
        data = vocabulary.read_bytes()
        magic, count = struct.unpack_from("<II", data)
        assert magic == 0x4B564F43 and 7 <= count <= 128
        offset = 8
        tokens = []
        for _ in range(count):
            _, length = struct.unpack_from("<fH", data, offset)
            offset += 6
            tokens.append(data[offset:offset + length].decode("utf-8"))
            offset += length
        assert offset == len(data)
        assert tokens[:7] == ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
                              "<|context|>", "<|query|>", "<|response|>"]

        graph = temp / "graph.kgraph"
        compile_graph(ROOT / "data/sample/sample_graph.json", graph)
        compiled = graph.read_bytes()
        magic, version, nodes, edges, node_at, csr_at, edge_at, string_at, string_size = \
            struct.unpack_from("<IIIIQQQQQ", compiled)
        assert (magic, version, nodes, edges, node_at) == (0x5052474B, 3, 6, 5, 56)
        assert csr_at == node_at + nodes * 44
        assert edge_at == csr_at + (nodes + 1) * 8
        assert string_at == edge_at + edges * 12
        assert len(compiled) == string_at + string_size
        inspected = inspect_graph(graph)
        assert inspected["version"] == 3 and len(inspected["edges"]) == edges
        assert all("template" in node and "slots" in node and "summary" in node
                   for node in inspected["nodes"])
    if args.config:
        verify_artifacts(args.profile, args.config, args.model, args.vocab)
    print("Binary format and C ABI parity checks passed")


if __name__ == "__main__":
    main()
