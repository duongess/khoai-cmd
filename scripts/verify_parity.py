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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "build" / "libkhoaillm.so")
    args = parser.parse_args()
    library = ctypes.CDLL(str(args.library.resolve()))
    library.khoai_version.restype = ctypes.c_char_p
    assert library.khoai_version() == b"0.1.0"

    header = KhoaiConfig.from_profile("dev").pack_header()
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
        export_vocab_to_bin(str(tokenizer_json), str(vocabulary))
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
        assert (magic, version, nodes, edges, node_at) == (0x5052474B, 1, 6, 5, 56)
        assert csr_at == node_at + nodes * 16
        assert edge_at == csr_at + (nodes + 1) * 8
        assert string_at == edge_at + edges * 12
        assert len(compiled) == string_at + string_size
        assert len(inspect_graph(graph)["edges"]) == edges
    print("Binary format and C ABI parity checks passed")


if __name__ == "__main__":
    main()
