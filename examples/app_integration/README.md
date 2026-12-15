# khoai-cmd integration examples

Each example loads a matching KHOA model and KVOC vocabulary, optionally loads a KGRP graph, then calls the C ABI. Build and install the library first.

- C++: build CMake target `khoai_cmd_app` or link with `pkg-config --cflags --libs khoaillm`.
- Python: set `KHOAI_LIBRARY` to the installed shared library and run `python query.py MODEL VOCAB GRAPH QUERY`.
- Go: enable cgo and run `go run main.go MODEL VOCAB GRAPH QUERY` with `PKG_CONFIG_PATH` pointing to `khoaillm.pc`.
