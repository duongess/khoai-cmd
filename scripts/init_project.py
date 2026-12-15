#!/usr/bin/env python3
"""Name a cloned template and enable its C ABI integration example."""
import argparse
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "# BEGIN KHOAI APP TARGET"
END = "# END KHOAI APP TARGET"


def initialize(name: str, clean_samples: bool) -> None:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
        raise ValueError("project name must start with a letter and contain only letters, digits, '-' or '_'")
    cmake = ROOT / "CMakeLists.txt"
    source = cmake.read_text(encoding="utf-8")
    project = name.replace("-", "_")
    examples = ROOT / "examples" / "app_integration"
    for path in (examples / "cpp" / "main.cpp", examples / "python" / "query.py",
                 examples / "go" / "main.go"):
        if not path.is_file():
            raise RuntimeError(f"missing integration template: {path}")
    source, count = re.subn(r"(?m)^project\([^\s)]+([^\n]*)\)$",
                            lambda match: f"project({project}{match.group(1)})",
                            source, count=1)
    if count != 1:
        raise RuntimeError("expected one CMake project declaration")
    target = f"{project}_app"
    block = (f"{BEGIN}\n"
             f"add_executable({target} examples/app_integration/cpp/main.cpp)\n"
             f"target_link_libraries({target} PRIVATE khoaillm)\n"
             f"{END}")
    if BEGIN in source and END in source:
        source = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), block,
                        source, count=1, flags=re.DOTALL)
    else:
        source = source.rstrip() + "\n\n" + block + "\n"
    cmake.write_text(source, encoding="utf-8")

    (examples / "README.md").write_text(
        f"# {name} integration examples\n\n"
        "Each example loads a matching KHOA model and KVOC vocabulary, optionally loads a "
        "KGRP graph, then calls the C ABI. Build and install the library first.\n\n"
        f"- C++: build CMake target `{target}` or link with `pkg-config --cflags --libs khoaillm`.\n"
        "- Python: set `KHOAI_LIBRARY` to the installed shared library and run `python query.py MODEL VOCAB GRAPH QUERY`.\n"
        "- Go: enable cgo and run `go run main.go MODEL VOCAB GRAPH QUERY` with `PKG_CONFIG_PATH` pointing to `khoaillm.pc`.\n",
        encoding="utf-8")
    if clean_samples:
        shutil.rmtree(ROOT / "data" / "sample", ignore_errors=True)
    print(f"Initialized {name} with CMake target {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="downstream project name, such as khoai-cmd")
    parser.add_argument("--clean-samples", action="store_true", help="remove bundled sample datasets")
    arguments = parser.parse_args()
    initialize(arguments.name, arguments.clean_samples)
