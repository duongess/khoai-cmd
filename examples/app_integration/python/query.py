"""Call the installed C ABI from Python without a Python package dependency."""
import argparse
import ctypes as c
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("vocab")
    parser.add_argument("graph")
    parser.add_argument("query")
    args = parser.parse_args()
    lib = c.CDLL(os.environ.get("KHOAI_LIBRARY", "libkhoaillm.so"))
    lib.khoai_version.restype = c.c_char_p
    lib.khoai_engine_create.argtypes = [c.c_size_t]
    lib.khoai_engine_create.restype = c.c_void_p
    lib.khoai_load_model.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p]
    lib.khoai_load_graph_rag.argtypes = [c.c_void_p, c.c_char_p]
    lib.khoai_set_system_prompt.argtypes = [c.c_void_p, c.c_char_p]
    lib.khoai_query.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p, c.c_void_p, c.c_size_t]
    lib.khoai_engine_free.argtypes = [c.c_void_p]
    engine = lib.khoai_engine_create(0)
    if not engine:
        raise RuntimeError("could not create engine")
    try:
        if lib.khoai_load_model(engine, os.fsencode(args.model), os.fsencode(args.vocab)) != 0:
            raise RuntimeError("could not load model or vocabulary")
        if lib.khoai_load_graph_rag(engine, os.fsencode(args.graph)) != 0:
            raise RuntimeError("could not load graph")
        if lib.khoai_set_system_prompt(engine, b"Answer briefly.") != 0:
            raise RuntimeError("could not set prompt")
        output = c.create_string_buffer(4096)
        if lib.khoai_query(engine, args.query.encode(), None, output, len(output)) != 0:
            raise RuntimeError("query failed")
        print(output.value.decode("utf-8", errors="replace"))
    finally:
        lib.khoai_engine_free(engine)


if __name__ == "__main__":
    main()
