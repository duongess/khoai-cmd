import json
import os
import struct
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import KhoaiConfig


def export_vocab_to_bin(json_path: str = "tokenizer/khoai_tokenizer.json",
                        out_path: str = "checkpoints/vocab.bin",
                        expected_vocab_size: int | None = None, profile: str = "dev"):
    """Chuyển đổi file tokenizer JSON sang định dạng nhị phân thuần túy cho C++ Engine."""
    expected_vocab_size = (KhoaiConfig.from_profile(profile).vocab_size
                           if expected_vocab_size is None else expected_vocab_size)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab: dict[str, int] = data["model"]["vocab"]
    merges: list[str] = data["model"]["merges"]
    if len(vocab) != expected_vocab_size or set(vocab.values()) != set(range(expected_vocab_size)):
        raise ValueError("tokenizer vocabulary does not match the active profile")

    # Sắp xếp token theo đúng thứ tự ID từ 0 -> vocab_size - 1
    id_to_token = [None] * len(vocab)
    for tok_str, tok_id in vocab.items():
        id_to_token[tok_id] = tok_str

    # Gán điểm ưu tiên (score) cho từng token dựa trên thứ tự xuất hiện trong bảng merges
    # Token xuất hiện càng sớm trong merges có điểm càng cao (ưu tiên ghép trước)
    merge_ranks = {}
    for rank, pair in enumerate(merges):
        merged_str = "".join(pair.split(" ")) if isinstance(pair, str) else "".join(pair)
        if merged_str not in merge_ranks:
            merge_ranks[merged_str] = float(len(merges) - rank)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        # Header: magic "KVOC" (0x4B564F43) + vocab_size (uint32)
        f.write(struct.pack("<II", 0x4B564F43, len(id_to_token)))

        for tok_str in id_to_token:
            tok_bytes = tok_str.encode("utf-8")
            score = merge_ranks.get(tok_str, 0.0)
            # Ghi: [score (float32)][length (uint16)][utf8_bytes]
            f.write(struct.pack("<fH", score, len(tok_bytes)))
            f.write(tok_bytes)

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[DONE] Da xuat {out_path} ({size_kb:.1f} KB, {len(id_to_token)} tokens)")


if __name__ == "__main__":
    from emend_reporter import install_excepthook
    install_excepthook()
    export_vocab_to_bin()
