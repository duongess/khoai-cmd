# khoai-llm

`khoai-llm` is a C++20 offline inference library and a training template. Its Q4_0 model, KVOC vocabulary, and KGRP knowledge graph are local files. The library contains no application-specific prompts or knowledge; a downstream application supplies them. The steps below use `khoai-cmd` as an example project.

## Step 0: Initialize a new project from the template

Install Python 3.12, Poetry, CMake, a C++20 compiler, and Git. Clone the template, name the downstream project, and configure its local environment:

```sh
git clone <template-repository-url> khoai-cmd
cd khoai-cmd
python3 scripts/init_project.py --name khoai-cmd
cp .env.example .env
poetry -C trainer install --no-root
```

`init_project.py` keeps the `khoaillm` library and C ABI, renames the CMake project, and enables the C++ integration example. Add `--clean-samples` only if you want to remove the bundled example inputs. Keep `.env` private. Set `KHOAI_PYTHON` to the Poetry interpreter for stages that need trainer dependencies:

```sh
export KHOAI_PYTHON="$(poetry -C trainer env info --path)/bin/python"
KHOAI_DEMO_STEPS=30 scripts/demo_end_to_end.sh
```

The demo builds the library, prepares the bundled sample corpus, trains a short `dev` model, compiles a sample graph, and runs the CLI in a temporary directory. It does not replace your project data.

## Step 1: Distill a knowledge graph and Q&A corpus

Prepare seed items with stable IDs. For `khoai-cmd`, seeds might describe commands, options, and their relationships:

```sh
mkdir -p data/raw
cat > data/raw/seeds.json <<'JSON'
{
  "seeds": [
    {"seed_id": "status", "label": "status command", "content": "Shows working tree changes."},
    {"seed_id": "diff", "label": "diff command", "content": "Shows line-level changes."}
  ]
}
JSON
```

Edit `.env` to set `DISTILL_API_URL`, `DISTILL_API_KEY`, and `DISTILL_MODEL` for an OpenAI-compatible chat completions service. The URL may be a `/v1` base URL or a full `/chat/completions` URL; a local service that needs no key may leave the key empty. Process environment variables override `.env`. The distillation scripts use only the Python standard library and make API calls; review the service's usage terms and costs before running large datasets.

Customize the commented `SYSTEM_PROMPT` and `USER_PROMPT_TEMPLATE` near the top of [`distill_graph.py`](trainer/distill/distill_graph.py) and [`distill_qa.py`](trainer/distill/distill_qa.py) for your domain. Keep the documented output keys. Run the two separate stages:

```sh
scripts/distill_graph.sh
scripts/distill_qa.sh
```

The first stage merges validated directed nodes and edges into `data/graph.json`; its progress file lets it skip completed seed IDs on rerun. The second stage appends validated `{system, context, user, assistant}` records to `data/raw/instructions.jsonl` and skips source IDs already in that file. Use `--input` and `--output` to select other files, `--limit N` for a small trial, and `--help` for usage. `data/` outputs are ignored by Git by default, so explicitly add curated datasets if you intend to version them.

## Step 2: Edit and compile the knowledge graph

Open the local editor at `http://127.0.0.1:8080`, review the generated graph, and save any corrections. It binds only to loopback.

```sh
scripts/run_graph_editor.sh
# In another terminal after editing:
scripts/compile_graph.sh
```

`compile_graph.sh` compiles `data/graph.json`, `data/seeds/index_seeds.jsonl`, and `data/lexicon/synonyms.json` into `data/graph.kgraph` and immediately inspects the binary. Curated JSON nodes have exactly `id`, `tool`, `label`, `command`, `summary`, `tags`, `template`, and `slots`. `template` is a command string with lowercase `{slot_name}` placeholders; `slots` lists each distinct placeholder once, or `[]` when the template is static. Directed edges have `source`, `target`, `edge_type`, and `weight`. Node IDs must be unique, every edge endpoint must exist, template placeholders must match `slots` exactly, and weights must be finite and nonnegative. Run `python3 scripts/migrate_graph_slots.py` to add default templates and slots to an older curated graph, then `python3 trainer/data/graph_editor/graph_tool.py validate data/graph.json` to check it without writing a binary. The compiler also accepts the legacy `node_id`, `node_type`, `label`, `content` and `from`, `to` shape used by sample graphs. The compiled KGRP v3 graph contains seeds and node metadata; the reader still accepts v1 and v2. For custom paths, use `scripts/compile_graph.sh --input PATH --output PATH` and optionally `--seeds PATH --lexicon PATH`.

Run `python3 scripts/eval_retrieval_v3.py` after building `khoai_query` to tune retrieval on validation nodes and write `data/processed/retrieval_eval_v3.json`. It applies the hidden-seed constraint before reporting test recall and five hidden-node draws. `khoai_query --retrieve-only --json GRAPH QUERY` uses BM25F-style scoring for v3 and returns selected IDs, scores, templates, slots, and summaries; `--no-seeds` measures the seedless path and `--legacy` selects the older diagnostic scorer.

Run `python3 scripts/expand_graph_from_tldr.py --pages /tmp/tldr/pages --target-nodes 1100` to add local tldr command examples across eight domains. The script preserves existing nodes, deduplicates commands, links related entries, validates the result, and prints domain counts. Expanded examples adapt [tldr-pages](https://github.com/tldr-pages/tldr) content by the tldr-pages team and contributors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); their placeholders, labels, and summaries are modified for this graph.

## Step 3: Prepare the tokenizer and train the model

```sh
scripts/prepare_data.sh --profile dev
scripts/train.sh --profile dev --mode sft --steps 1500
```

Preparation reads `data/raw/instructions.jsonl`, trains Metaspace BPE, writes `data/model/vocab.bin` (KVOC), and creates pretraining and SFT token arrays. Training exports a profile-specific Q4_0 file and copies it to `data/model/model.bin` after checking that its vocabulary count matches `vocab.bin`. The tokenizer must be rebuilt when corpus or tokenizer settings change; keep the resulting model and vocabulary together.

Profiles are `dev` (small, fast iteration), `mid`, `plus`, and `prod` (largest). The same `--profile` must be used for preparation and training because sequence lengths differ. `scripts/train.sh` defaults to `dev` and SFT, supports `--resume`, and still accepts its older positional form `DATASET.jsonl [PROFILE] [MODE] [STEPS]`. `scripts/prepare_data.sh --help` and `scripts/train.sh --help` list all options.

## Step 4: Build and run C++ inference

```sh
scripts/build.sh --test
scripts/query.sh "How do I inspect changes?" "Answer concisely using the graph."
```

`build.sh` configures a Release build of `build/libkhoaillm.so` and `build/khoai_query`; `--test` also runs CTest. `query.sh` passes the matching `data/model/model.bin`, `data/model/vocab.bin`, and `data/graph.kgraph` to the CLI. The query is required and a system prompt is optional.

To link `libkhoaillm` into a downstream native application such as `khoai-cmd`, install the library, public C header, and `pkg-config` metadata:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j
cmake --install build
PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig" pkg-config --cflags --libs khoaillm
```

Use the C ABI declared in [`include/khoai_llm.h`](include/khoai_llm.h). C++, Python `ctypes`, and Go `cgo` examples are in [`examples/app_integration`](examples/app_integration). The exact KHOA, KVOC, and KGRP layouts are documented in [`docs/BINARY_FORMAT.md`](docs/BINARY_FORMAT.md).

## Technical reference

KHOA v1 model files begin with a 64-byte little-endian header, followed by float32 normalization vectors and Q4_0 matrices with 18-byte blocks of 32 values. KVOC stores the token count, then scores, lengths, and UTF-8 token bytes. KGRP v3 stores directed graph nodes, embedded index seeds, metadata, and edges with CSR offsets. See [`docs/BINARY_FORMAT.md`](docs/BINARY_FORMAT.md) for exact fields, magic values, and validation rules.

## C ABI

Include [`include/khoai_llm.h`](include/khoai_llm.h) and link `-lkhoaillm`. Create an engine, load the model and vocabulary, optionally load the graph, set a system prompt, call `khoai_query()`, and free the engine. API calls return zero on success and `-1` on failure; the output is a caller-owned, NUL-terminated buffer. The generation config controls token limit, temperature (`0` for greedy), top-p, repetition penalty, stop IDs, BM25 seed count and score, hop limit, context node limit, and allowed edge types. A null config uses the defaults listed in the header.

`khoai_reset_session()` invalidates all KV entries. A query evaluates the system prompt prefix once and calls `keep_prefix_kv_cache(prefix_tokens)` after generation; later queries reuse those evaluated prefix tokens. Setting a new system prompt invalidates the prefix. In C++, `KhoaiTransformer::reset_kv_cache()` and `keep_prefix_kv_cache(size_t)` provide the same control explicitly. A reset changes cache validity; stale bytes are never attended to.

Generation and Q4_0 matrix-vector multiplication use preallocated buffers. Tokenization and retrieval allocate before the generation loop. The API is synchronous and an engine instance should be used by one thread at a time. Retrieved graph context is clipped to the model's sequence capacity so the full user query fits.

## Graph format and retrieval

Input JSON contains `nodes` with `node_id`, `node_type`, `label`, `content`, and `edges` with `from`, `to`, `edge_type`, `weight`. All edges are directed. See [`tests/graph.json`](tests/graph.json) for a small example.

```sh
python3 trainer/data/graph_editor/graph_tool.py compile tests/graph.json data/graph.kgraph
python3 trainer/data/graph_editor/graph_tool.py inspect data/graph.kgraph
scripts/run_graph_editor.sh
```

The `.kgraph` KGRP v3 file has a 56-byte little-endian header, 44-byte node records, a 64-bit CSR offset array, fixed directed edge records, and a NUL-terminated UTF-8 string table. The C++ reader validates bounds before mapping records. Soft retrieval scores tool, label plus summary, and seed fields independently with BM25-style length normalization and per-query channel normalization. Whole-word tool mentions and bilingual synonym expansion refine ranking; other tools receive a configurable score multiplier instead of a hard filter. The legacy BM25 diagnostic path remains available. The bounded weighted traversal still supplies graph context to inference.

## Training and export

Provide one or more JSONL files with objects containing `system`, `context`, `user`, and `assistant` strings. `system` and `context` may be empty. For example:

```json
{"system":"Answer concisely.","context":"git status shows working tree changes.","user":"How do I inspect changes?","assistant":"Run git status."}
```

```sh
python3 trainer/data/prepare_corpus.py instructions.jsonl --profile dev
python3 trainer/train.py --profile dev --mode sft --steps 1500
# or: python3 trainer/train.py --data instructions.jsonl --profile dev --mode sft --steps 1500
```

The preparation step trains Metaspace BPE, exports `vocab.bin`, and writes generic pretraining and SFT token arrays. Training exports a matching Q4_0 model. Rebuild the vocabulary whenever training data or tokenizer settings change; existing model files with a different vocabulary size cannot be paired with it.

## Emend error reporting

Copy `.env.example` to `.env` in the repository root and replace `<ingest key>` with the project's actual ingest key. Keep `.env` private. `EMEND_INGEST_URL` and `EMEND_INGEST_KEY` can also be set as process environment variables; environment values take precedence over `.env`. Optional `APP_ENV` and `APP_RELEASE` values are included in reports. Reporting is disabled when either ingest value is missing.

The Python training, corpus, tokenizer, graph compiler, and graph editor entry points report uncaught exceptions. The C++ library reports engine creation, model and graph loading, and query exceptions at the C ABI boundary. Reports include repository-relative source paths where possible. Python sends uncaught errors before process exit, while C++ sends synchronously with a five-second timeout. A reporting failure never changes the original program result.

C++ reporting requires libcurl development headers and library. CMake enables it automatically when they are found; the configure output says when they are missing. Install the development package for your platform (for example, `libcurl4-openssl-dev` on Debian or Ubuntu), then reconfigure and rebuild. Set `-DKHOAI_ENABLE_EMEND=OFF` to omit reporting explicitly.
