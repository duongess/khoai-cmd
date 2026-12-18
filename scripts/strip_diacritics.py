import json
import unicodedata
from pathlib import Path

SRC = Path("data/raw/instructions.jsonl")
OUT = Path("data/raw/instructions.augmented.jsonl")


def strip_diacritics(text: str) -> str:
    # Chuan hoa NFD de tach dau, rieng đ/Đ xu ly thu cong
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def main() -> None:
    total = 0
    unaccented_user = 0
    added = 0
    seen_keys = set()
    rows = []

    with SRC.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            total += 1

            user = row.get("user", "")
            user_ascii = strip_diacritics(user)
            if user == user_ascii:
                unaccented_user += 1

            # Ghi nhan khoa goc de tranh sinh trung
            key = (
                row.get("system", ""),
                row.get("context", ""),
                user,
                row.get("assistant", ""),
            )
            seen_keys.add(key)

    with OUT.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

            user = row.get("user", "")
            user_ascii = strip_diacritics(user)
            if user_ascii != user:
                aug_row = dict(row)
                aug_row["user"] = user_ascii
                # Giu nguyen assistant co dau de model hoc tra loi chuan
                aug_key = (
                    aug_row.get("system", ""),
                    aug_row.get("context", ""),
                    user_ascii,
                    aug_row.get("assistant", ""),
                )
                if aug_key not in seen_keys:
                    seen_keys.add(aug_key)
                    out.write(json.dumps(aug_row, ensure_ascii=False) + "\n")
                    added += 1

    print(f"goc={total} user_khong_dau={unaccented_user} them_moi={added} tong={total + added}")


if __name__ == "__main__":
    main()