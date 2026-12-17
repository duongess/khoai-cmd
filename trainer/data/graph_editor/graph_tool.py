"""Compile and inspect generic directed graphs in the mmap-friendly KGRP v1 CSR format."""
import argparse
import json
import math
from pathlib import Path
import struct

HEADER = struct.Struct("<IIIIQQQQQ")
NODE = struct.Struct("<IIII")
EDGE = struct.Struct("<IIf")
U64 = struct.Struct("<Q")
MAGIC = 0x5052474B


def compile_graph(source: Path, output: Path) -> None:
    graph = json.loads(source.read_text(encoding="utf-8"))
    nodes = graph["nodes"]
    edges = graph.get("edges", [])
    ids = [str(node.get("id", node.get("node_id"))) for node in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate node ID")
    positions = {node_id: i for i, node_id in enumerate(ids)}
    strings = bytearray()
    offsets = {}

    def add(text: str) -> int:
        if not isinstance(text, str) or not text:
            raise ValueError("graph strings must be nonempty")
        if "\0" in text:
            raise ValueError("NUL in graph string")
        if text not in offsets:
            offsets[text] = len(strings)
            strings.extend(text.encode("utf-8") + b"\0")
        return offsets[text]

    node_data = bytearray()
    for node in nodes:
        if "summary" in node:
            content = f"{node['summary']} {node['command']}"
            node_type = "command"
        else:
            content = node["content"]
            node_type = node.get("node_type", "document")
        node_data.extend(NODE.pack(add(str(node.get("id", node.get("node_id")))), add(node["label"]),
                                   add(content), add(node_type)))
    adjacency = [[] for _ in nodes]
    for edge in edges:
        src = positions[str(edge.get("source", edge.get("from")))]
        dst = positions[str(edge.get("target", edge.get("to")))]
        weight = float(edge.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("edge weight must be finite and nonnegative")
        adjacency[src].append((dst, add(edge["edge_type"]), weight))
    csr = bytearray(U64.pack(0))
    edge_data = bytearray()
    for group in adjacency:
        group.sort(key=lambda item: item[2], reverse=True)
        for dst, edge_type, weight in group:
            edge_data.extend(EDGE.pack(dst, edge_type, weight))
        csr.extend(U64.pack(len(edge_data) // EDGE.size))
    node_offset = HEADER.size
    csr_offset = node_offset + len(node_data)
    edge_offset = csr_offset + len(csr)
    string_offset = edge_offset + len(edge_data)
    header = HEADER.pack(MAGIC, 1, len(nodes), len(edges), node_offset, csr_offset,
                         edge_offset, string_offset, len(strings))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(header + node_data + csr + edge_data + strings)


def inspect_graph(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise ValueError("truncated header")
    magic, version, n, m, no, co, eo, so, size = HEADER.unpack_from(data)
    if magic != MAGIC or version != 1 or no + n * NODE.size > len(data) or \
       co + (n + 1) * U64.size > len(data) or eo + m * EDGE.size > len(data) or \
       so + size > len(data):
        raise ValueError("invalid graph")
    def text(offset):
        if offset >= size:
            raise ValueError("invalid string offset")
        end = data.find(b"\0", so + offset, so + size)
        if end < 0:
            raise ValueError("unterminated string")
        return data[so + offset:end].decode("utf-8")
    nodes = []
    for i in range(n):
        node_id, label, content, node_type = NODE.unpack_from(data, no + i * NODE.size)
        nodes.append({"node_id": text(node_id), "label": text(label),
                      "content": text(content), "node_type": text(node_type)})
    csr = [U64.unpack_from(data, co + i * U64.size)[0] for i in range(n + 1)]
    if csr[0] != 0 or csr[-1] != m or csr != sorted(csr):
        raise ValueError("invalid CSR offsets")
    edges = []
    for src in range(n):
        for i in range(csr[src], csr[src + 1]):
            dst, edge_type, weight = EDGE.unpack_from(data, eo + i * EDGE.size)
            if dst >= n:
                raise ValueError("invalid target")
            edges.append({"from": nodes[src]["node_id"], "to": nodes[dst]["node_id"],
                          "edge_type": text(edge_type), "weight": weight})
    return {"nodes": nodes, "edges": edges}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compiler = sub.add_parser("compile")
    compiler.add_argument("source", type=Path)
    compiler.add_argument("output", type=Path)
    inspector = sub.add_parser("inspect")
    inspector.add_argument("graph", type=Path)
    args = parser.parse_args()
    if args.command == "compile":
        compile_graph(args.source, args.output)
    else:
        print(json.dumps(inspect_graph(args.graph), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from emend_reporter import install_excepthook
    install_excepthook()
    main()
