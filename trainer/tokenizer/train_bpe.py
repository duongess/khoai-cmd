"""Train the Metaspace BPE vocabulary consumed by the C++ tokenizer."""
import argparse
import json
from pathlib import Path
import re
import sys
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import KhoaiConfig

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
                  "<|context|>", "<|query|>", "<|response|>", "<|template|>"]
CONTROL_BOUNDARIES = re.compile(
    "|".join(re.escape(token) for token in SPECIAL_TOKENS) + r"|<\||\|>"
)


def corpus_segments(corpus_files: list[str]):
    """Yield plain text between control tokens and control delimiters."""
    for corpus_file in corpus_files:
        with open(corpus_file, encoding="utf-8") as source:
            for line in source:
                for segment in CONTROL_BOUNDARIES.split(line):
                    if segment:
                        yield segment


def train_tokenizer(corpus_files: list[str], save_path: str = "trainer/tokenizer/khoai_tokenizer.json",
                    vocab_size: int | None = None, profile: str = "dev") -> None:
    vocab_size = KhoaiConfig.from_profile(profile).vocab_size if vocab_size is None else vocab_size
    if vocab_size < len(SPECIAL_TOKENS) or vocab_size > 65535:
        raise ValueError("vocab_size must fit uint16 tokens and special tokens")
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁")
    tokenizer.decoder = decoders.Metaspace(replacement="▁")
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    tokenizer.train_from_iterator(corpus_segments(corpus_files),
                                  trainer=trainers.BpeTrainer(vocab_size=vocab_size,
                                      special_tokens=SPECIAL_TOKENS, show_progress=True))
    for index, token in enumerate(SPECIAL_TOKENS):
        if tokenizer.token_to_id(token) != index:
            raise RuntimeError("special token order changed")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)
    # BPE can return fewer entries than requested for a small corpus. Reserve
    # control tokens so KVOC and KHOA use the exact profile size. Inference
    # already hides <|...|> pieces if an untrained model selects one.
    path = Path(save_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    if any(marker in str(merge) for merge in data["model"]["merges"]
           for marker in ("<|", "|>")):
        raise RuntimeError("BPE learned a merge across a control delimiter")
    if len(vocab) > vocab_size:
        raise ValueError("corpus alphabet exceeds the selected vocabulary size")
    for token_id in range(len(vocab), vocab_size):
        token = f"<|khoai_unused_{token_id:06d}|>"
        if token in vocab:
            raise ValueError("reserved token collides with corpus vocabulary")
        vocab[token] = token_id
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    if Tokenizer.from_file(save_path).get_vocab_size() != vocab_size:
        raise ValueError("tokenizer did not retain the requested vocabulary size")


if __name__ == "__main__":
    from emend_reporter import install_excepthook
    install_excepthook()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="+", help="UTF-8 text files")
    parser.add_argument("--output", default="trainer/tokenizer/khoai_tokenizer.json")
    parser.add_argument("--profile", default="dev", choices=KhoaiConfig.PROFILES)
    parser.add_argument("--vocab-size", type=int, help="override for standalone tokenizer experiments")
    args = parser.parse_args()
    train_tokenizer(args.corpus, args.output, args.vocab_size, args.profile)
