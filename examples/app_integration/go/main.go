package main

/*
#cgo pkg-config: khoaillm
#include <khoai_llm.h>
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"os"
	"unsafe"
)

func main() {
	if len(os.Args) != 5 {
		fmt.Fprintln(os.Stderr, "usage: app MODEL VOCAB GRAPH QUERY")
		os.Exit(2)
	}
	engine := C.khoai_engine_create(0)
	if engine == nil {
		panic("could not create engine")
	}
	defer C.khoai_engine_free(engine)
	model, vocab, graph, query := C.CString(os.Args[1]), C.CString(os.Args[2]), C.CString(os.Args[3]), C.CString(os.Args[4])
	defer C.free(unsafe.Pointer(model))
	defer C.free(unsafe.Pointer(vocab))
	defer C.free(unsafe.Pointer(graph))
	defer C.free(unsafe.Pointer(query))
	if C.khoai_load_model(engine, model, vocab) != 0 || C.khoai_load_graph_rag(engine, graph) != 0 {
		panic("could not load artifacts")
	}
	prompt := C.CString("Answer briefly.")
	defer C.free(unsafe.Pointer(prompt))
	if C.khoai_set_system_prompt(engine, prompt) != 0 {
		panic("could not set prompt")
	}
	output := make([]C.char, 4096)
	if C.khoai_query(engine, query, nil, &output[0], C.size_t(len(output))) != 0 {
		panic("query failed")
	}
	fmt.Println(C.GoString(&output[0]))
}
