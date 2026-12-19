# Proposed prompt contract

This document specifies the prompt bytes for a future corpus and inference alignment. The current corpus renderer and C ABI prompt construction have not adopted this layout. These fixtures and parity tests establish the expected bytes before that change; they do not train or export a model.

## Layout

Render UTF-8 text by concatenating these parts in order, without spaces or newlines other than those explicitly supplied:

```text
[system + "\n" if system is nonempty]
[<|context|> + context if context is nonempty]
<|template|> + template
<|query|> + query
<|response|> + target + <|eos|>
```

The brackets and `+` above describe concatenation; they are not output bytes. `template`, `query`, and `target` are required nonempty strings. `system` and `context` are optional strings; a null dataset context means an empty string. Field contents are copied verbatim, with no trimming, normalization, escaping, or implicit separator. A CWD line belongs in `context`, not in `query`. A negative example renders the literal target `none` in the same layout. The inference prompt ends immediately after `<|response|>`; the answer and `<|eos|>` are generated afterward.

`<|context|>`, `<|query|>`, `<|response|>`, and `<|eos|>` retain their existing special-token IDs. When this contract is adopted, add `<|template|>` after the existing seven special tokens, preserving IDs 0 through 6. The rendered text does not include `<|bos|>` or `<|pad|>`. SFT loss covers target and EOS tokens only; prompt and padding targets remain masked to `-100`.

## Shared byte fixtures

Each `tests/fixtures/prompt_contract_*.fixture` file has exactly six UTF-8 lines, in this order: `system=`, `context=`, `template=`, `query=`, `target=`, and `expected=`. The value is everything after the first `=` on its line. Fixture values are single-line strings. Only in `expected`, the two bytes `\n` stand for one line-feed byte; otherwise its value is the complete rendered text with no terminal newline. The positive, `none`, and CWD cases exercise the optional sections and target forms. The Python and C++ tests read the same files, compare their output to `expected` as UTF-8 bytes, and compare the two renderers' bytes with each other.

## Adoption boundary

Today `trainer/data/prepare_corpus.py` omits `template`, while `api/engine.cpp` receives no template and builds graph context from retrieved labels. The CWD wrapper currently prefixes the query argument. Adopting this contract requires changes to those production paths and a runtime source for the exact template. Existing KGRP nodes do not serialize templates. The parity tests here verify the proposed text contract only; they do not assert that the current training or inference path uses it.
