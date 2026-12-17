from dataclasses import dataclass
from pathlib import Path
import struct

# Resolve data paths relative to the khoai-llm repository.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = REPO_ROOT / "data"
RAW_PATH: Path = DATA_PATH / "raw"
PROCESSED_PATH: Path = DATA_PATH / "processed"
MODEL_PATH: Path = DATA_PATH / "model"
TOKENIZER_JSON_PATH: Path = REPO_ROOT / "trainer" / "tokenizer" / "khoai_tokenizer.json"


@dataclass
class KhoaiConfig:
    vocab_size: int = 2200
    tokenizer_vocab_size: int = 2200
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 4096
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    MAGIC_NUMBER: int = 0x4B484F41  # "KHOA"
    VERSION: int = 1
    QUANT_Q4_0: int = 1
    BLOCK_SIZE: int = 32

    @classmethod
    def from_profile(cls, profile: str = "dev") -> "KhoaiConfig":
        """Tạo cấu hình tự động theo phần cứng: dev/mid/plus/prod."""
        
        if profile == "prod":
            return cls()
        if profile == "dev":
            return cls(
                vocab_size=2200,
                d_model=256,
                n_layers=4,
                n_heads=8,
                n_kv_heads=2,
                d_ff=512,
                max_seq_len=128,
            )
        if profile == "mid":
            return cls(
                vocab_size=2200,
                d_model=512,
                n_layers=8,
                n_heads=8,
                n_kv_heads=2,
                d_ff=1536,
                max_seq_len=256,
            )
        if profile == "plus":
            return cls(
                vocab_size=2200,
                d_model=768,
                n_layers=12,
                n_heads=12,
                n_kv_heads=4,
                d_ff=3072,
                max_seq_len=256,
            )
        if profile == "cmd":
            return cls(
                vocab_size=2200,
                d_model=1024,
                n_layers=16,
                n_heads=12,
                n_kv_heads=4,
                d_ff=3072,
                max_seq_len=1024,
            )
        raise ValueError(f"Profile khong hop le: {profile}")

    def pack_header(self, quant_type: int = 1) -> bytes:
        """Đóng gói chính xác 64 bytes Header ở đầu file .bin cho C++ đọc."""
        header = struct.pack(
            "<10I24s",
            self.MAGIC_NUMBER,
            self.VERSION,
            self.vocab_size,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.d_ff,
            self.max_seq_len,
            quant_type,
            b"\x00" * 24,
        )
        assert len(header) == 64
        return header
