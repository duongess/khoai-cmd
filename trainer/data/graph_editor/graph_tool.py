"""Compile and inspect generic directed graphs in the mmap-friendly KGRP CSR format."""
import argparse
import json
import math
from pathlib import Path
import re
import struct

HEADER = struct.Struct("<IIIIQQQQQ")
NODE = struct.Struct("<IIII")
NODE_V2 = struct.Struct("<IIIIII")
EDGE = struct.Struct("<IIf")
U64 = struct.Struct("<Q")
MAGIC = 0x5052474B
SLOT_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_-]*)\}")
SLOT_NAME_RE = re.compile(r"[a-z][a-z0-9_]*\Z")
CURATED_NODE_FIELDS = frozenset(("id", "tool", "label", "command", "summary", "tags", "template", "slots"))
CURATED_METADATA_FIELDS = frozenset(("domain", "summary_vi", "summary_en"))
SLOT_FIELDS = frozenset(("name", "type", "required"))
SLOT_TYPES = frozenset(("port", "int", "path", "filename", "branch", "container", "image",
                        "host", "url", "package", "pattern", "user"))


def validate_json_graph(graph: dict) -> tuple[list, list, list[str], dict[str, int]]:
    """Validate curated templates and graph references before writing a KGRP file."""
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or \
       not isinstance(graph.get("edges", []), list):
        raise ValueError("graph must contain nodes and edges arrays")
    nodes = graph["nodes"]
    edges = graph.get("edges", [])
    ids = []
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError(f"node {index} must be an object")
        node_id = node.get("id", node.get("node_id"))
        if node_id is None or str(node_id) == "" or "\0" in str(node_id):
            raise ValueError(f"node {index} needs an ID")
        ids.append(str(node_id))
        if any(key in node for key in ("summary", "command", "template", "slots")):
            allowed = (CURATED_NODE_FIELDS, CURATED_NODE_FIELDS | CURATED_METADATA_FIELDS)
            if set(node) not in (*allowed, *(fields | {"aliases"} for fields in allowed)):
                raise ValueError(f"curated node {node_id} must have eight fields or eleven fields with metadata")
            for key in ("id", "tool", "label", "command", "summary", "template"):
                if not isinstance(node[key], str) or not node[key] or "\0" in node[key]:
                    raise ValueError(f"node {node_id} has invalid {key}")
            for key in CURATED_METADATA_FIELDS & node.keys():
                if not isinstance(node[key], str) or not node[key] or "\0" in node[key]:
                    raise ValueError(f"node {node_id} has invalid {key}")
            if not isinstance(node["tags"], list) or not node["tags"] or \
               any(not isinstance(tag, str) or not tag or "\0" in tag for tag in node["tags"]):
                raise ValueError(f"node {node_id} has invalid tags")
            if "aliases" in node and (not isinstance(node["aliases"], list) or
                    any(not isinstance(alias, str) or not alias or "\0" in alias
                        for alias in node["aliases"])):
                raise ValueError(f"node {node_id} has invalid aliases")
            slots = node["slots"]
            if not isinstance(slots, list):
                raise ValueError(f"node {node_id} has invalid slots")
            if CURATED_METADATA_FIELDS <= node.keys():
                if any(not isinstance(slot, dict) or set(slot) != SLOT_FIELDS or
                       not isinstance(slot.get("name"), str) or SLOT_NAME_RE.fullmatch(slot["name"]) is None or
                       not isinstance(slot.get("type"), str) or slot["type"] not in SLOT_TYPES or
                       not isinstance(slot.get("required"), bool)
                       for slot in slots):
                    raise ValueError(f"node {node_id} has invalid slots")
                slot_names = [slot["name"] for slot in slots]
            else:
                if any(not isinstance(slot, str) or SLOT_NAME_RE.fullmatch(slot) is None for slot in slots):
                    raise ValueError(f"node {node_id} has invalid slots")
                slot_names = slots
            if len(slot_names) != len(set(slot_names)):
                raise ValueError(f"node {node_id} has duplicate slots")
            used = set(SLOT_RE.findall(node["template"]))
            if used != set(slot_names):
                raise ValueError(f"node {node_id} template slots differ: expected {sorted(used)}, got {slot_names}")
        else:
            for key in ("label", "content"):
                if not isinstance(node.get(key), str) or not node[key] or "\0" in node[key]:
                    raise ValueError(f"node {node_id} has invalid {key}")
            node_type = node.get("node_type", "document")
            if not isinstance(node_type, str) or not node_type or "\0" in node_type:
                raise ValueError(f"node {node_id} has invalid node_type")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate node ID")
    positions = {node_id: i for i, node_id in enumerate(ids)}
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict):
            raise ValueError(f"edge {index} must be an object")
        src = edge.get("source", edge.get("from"))
        dst = edge.get("target", edge.get("to"))
        if str(src) not in positions or str(dst) not in positions:
            raise ValueError(f"edge {index} endpoint is absent from nodes")
        edge_type = edge.get("edge_type")
        if not isinstance(edge_type, str) or not edge_type or "\0" in edge_type:
            raise ValueError(f"edge {index} has invalid edge_type")
        weight = float(edge.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"edge {index} weight must be finite and nonnegative")
    return nodes, edges, ids, positions


def compile_graph(source: Path, output: Path) -> None:
    graph = json.loads(source.read_text(encoding="utf-8"))
    nodes, edges, _, positions = validate_json_graph(graph)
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
        aliases = node.get("aliases", [node[key] for key in ("summary_vi", "summary_en") if key in node])
        tags = node.get("tags", [])
        node_data.extend(NODE_V2.pack(add(str(node.get("id", node.get("node_id")))), add(node["label"]),
                                      add(content), add(node_type),
                                      add(json.dumps(aliases, ensure_ascii=False)),
                                      add(json.dumps(tags, ensure_ascii=False))))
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
    header = HEADER.pack(MAGIC, 2, len(nodes), len(edges), node_offset, csr_offset,
                         edge_offset, string_offset, len(strings))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(header + node_data + csr + edge_data + strings)


def inspect_graph(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise ValueError("truncated header")
    magic, version, n, m, no, co, eo, so, size = HEADER.unpack_from(data)
    node_struct = NODE if version == 1 else NODE_V2
    if magic != MAGIC or version not in (1, 2) or no + n * node_struct.size > len(data) or \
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
        fields = node_struct.unpack_from(data, no + i * node_struct.size)
        node_id, label, content, node_type = fields[:4]
        item = {"node_id": text(node_id), "label": text(label),
                "content": text(content), "node_type": text(node_type)}
        if version == 2:
            item["aliases"] = json.loads(text(fields[4]))
            item["tags"] = json.loads(text(fields[5]))
        nodes.append(item)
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
    validator = sub.add_parser("validate")
    validator.add_argument("source", type=Path)
    args = parser.parse_args()
    if args.command == "compile":
        compile_graph(args.source, args.output)
    elif args.command == "validate":
        nodes, edges, _, _ = validate_json_graph(json.loads(args.source.read_text(encoding="utf-8")))
        print(f"valid graph: {len(nodes)} nodes, {len(edges)} edges")
    else:
        print(json.dumps(inspect_graph(args.graph), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from emend_reporter import install_excepthook
    install_excepthook()
    main()
