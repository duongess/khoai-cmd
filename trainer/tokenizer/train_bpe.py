"""Train the Metaspace BPE vocabulary consumed by the C++ tokenizer."""
import argparse
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
                  "<|context|>", "<|query|>", "<|response|>"]


def train_tokenizer(corpus_files: list[str], save_path: str = "trainer/tokenizer/khoai_tokenizer.json",
                    vocab_size: int = 2200) -> None:
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁")
    tokenizer.decoder = decoders.Metaspace(replacement="▁")
    tokenizer.train(corpus_files, trainers.BpeTrainer(vocab_size=vocab_size,
                    special_tokens=SPECIAL_TOKENS, show_progress=True))
    for index, token in enumerate(SPECIAL_TOKENS):
        if tokenizer.token_to_id(token) != index:
            raise RuntimeError("special token order changed")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from emend_reporter import install_excepthook
    install_excepthook()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="+", help="UTF-8 text files")
    parser.add_argument("--output", default="trainer/tokenizer/khoai_tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=2200)
    args = parser.parse_args()
    train_tokenizer(args.corpus, args.output, args.vocab_size)
