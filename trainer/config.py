from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import struct
from typing import ClassVar

# Resolve data paths relative to the khoai-llm repository.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = REPO_ROOT / "data"
RAW_PATH: Path = DATA_PATH / "raw"
def configured_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


PROCESSED_PATH: Path = configured_path("DATA_DIR", DATA_PATH / "processed")
MODEL_PATH: Path = configured_path("MODEL_DIR", DATA_PATH / "model")
TOKENIZER_JSON_PATH: Path = configured_path(
    "TOKENIZER_JSON", REPO_ROOT / "trainer" / "tokenizer" / "khoai_tokenizer.json")


@dataclass
class KhoaiConfig:
    vocab_size: int = 2200
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 4096
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    MAGIC_NUMBER: ClassVar[int] = 0x4B484F41  # "KHOA"
    VERSION: ClassVar[int] = 1
    QUANT_Q4_0: ClassVar[int] = 1
    BLOCK_SIZE: ClassVar[int] = 32
    PROFILES: ClassVar[tuple[str, ...]] = ("dev", "mid", "plus", "prod", "cmd", "cmd-s", "cmd-m")

    @classmethod
    def from_profile(cls, profile: str = "dev") -> "KhoaiConfig":
        """Resolve and validate the one architecture definition for a profile."""
        if profile == "prod":
            config = cls()
        if profile == "dev":
            config = cls(
                vocab_size=2200,
                d_model=256,
                n_layers=4,
                n_heads=8,
                n_kv_heads=2,
                d_ff=512,
                max_seq_len=128,
            )
        if profile == "mid":
            config = cls(
                vocab_size=2200,
                d_model=512,
                n_layers=8,
                n_heads=8,
                n_kv_heads=2,
                d_ff=1536,
                max_seq_len=256,
            )
        if profile == "plus":
            config = cls(
                vocab_size=2200,
                d_model=768,
                n_layers=12,
                n_heads=12,
                n_kv_heads=4,
                d_ff=3072,
                max_seq_len=256,
            )
        if profile == "cmd":
            config = cls(
                vocab_size=4096,
                d_model=1536,
                n_layers=24,
                n_heads=12,
                n_kv_heads=4,
                d_ff=4096,
                max_seq_len=512,
            )
        if profile == "cmd-s":
            config = cls(
                vocab_size=4096,
                d_model=512,
                n_layers=8,
                n_heads=8,
                n_kv_heads=4,
                d_ff=1408,
                max_seq_len=512,
            )
        if profile == "cmd-m":
            config = cls(
                vocab_size=4096,
                d_model=768,
                n_layers=10,
                n_heads=12,
                n_kv_heads=4,
                d_ff=2048,
                max_seq_len=512,
            )
        if profile not in cls.PROFILES:
            raise ValueError(f"Unknown profile: {profile}")
        config.validate()
        return config

    def validate(self) -> None:
        dimensions = (self.vocab_size, self.d_model, self.n_layers, self.n_heads,
                      self.n_kv_heads, self.d_ff, self.max_seq_len)
        if any(type(value) is not int or value <= 0 or value > 0xFFFFFFFF for value in dimensions):
            raise ValueError("profile dimensions must be positive uint32 values")
        if self.vocab_size < 8 or self.vocab_size > 65535:
            raise ValueError("vocab_size must fit uint16 tokens and the eight special tokens")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("attention head dimensions are incompatible")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE head dimension must be even")
        if self.d_model % self.BLOCK_SIZE or self.d_ff % self.BLOCK_SIZE:
            raise ValueError("Q4 matrix columns must align to 32 values")

    def save_metadata(self, path: Path, profile: str) -> None:
        if self != self.from_profile(profile):
            raise ValueError("resolved config differs from the active profile")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"profile": profile, "config": asdict(self)}, indent=2) + "\n",
                        encoding="utf-8")

    @classmethod
    def load_metadata(cls, path: Path, profile: str) -> "KhoaiConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("profile") != profile or
                not isinstance(data.get("config"), dict) or
                set(data["config"]) != set(asdict(cls()))):
            raise ValueError("prepared config does not match the active profile")
        config = cls(**data["config"])
        config.validate()
        if config != cls.from_profile(profile):
            raise ValueError("profile changed since corpus preparation; prepare data again")
        return config

    def validate_vocab_file(self, path: Path) -> None:
        with path.open("rb") as stream:
            header = stream.read(8)
        if len(header) != 8 or struct.unpack("<II", header) != (0x4B564F43, self.vocab_size):
            raise ValueError("KVOC header does not match the active profile")

    def validate_model_file(self, path: Path) -> None:
        with path.open("rb") as stream:
            header = stream.read(64)
        if header != self.pack_header():
            raise ValueError("KHOA header does not match the active profile")

    def pack_header(self, quant_type: int = 1) -> bytes:
        """Đóng gói chính xác 64 bytes Header ở đầu file .bin cho C++ đọc."""
        self.validate()
        if quant_type != self.QUANT_Q4_0:
            raise ValueError("unsupported quantization type")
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
