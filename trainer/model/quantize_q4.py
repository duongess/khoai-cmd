import numpy as np
import torch
from config import KhoaiConfig, MODEL_PATH, PROCESSED_PATH
from model.architecture import KhoaiLM


def quantize_tensor_q4_0(tensor: torch.Tensor, block_size: int = 32) -> bytes:
    """Nén tensor float sang chuẩn Q4_0: mỗi block 32 số gồm 1 float16 scale + 16 bytes dữ liệu."""
    w = tensor.detach().cpu().float().numpy().flatten()
    assert w.size % block_size == 0, "Kich thuoc tensor phai chia het cho 32"

    blocks = w.reshape(-1, block_size)
    max_abs = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = max_abs / 7.0
    scales_safe = np.where(scales == 0, 1.0, scales)

    q = (np.clip(np.round(blocks / scales_safe), -8, 7).astype(np.int8) + 8).astype(np.uint8)
    packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)

    scales_u8 = scales.astype(np.float16).view(np.uint8)
    interleaved = np.hstack([scales_u8, packed])
    return interleaved.tobytes()


def export_to_bin(model: KhoaiLM, filepath: str,
                  metadata_path=None, vocab_path=None, profile: str = "dev"):
    """Xuất toàn bộ trọng số KhoaiLM ra file nhị phân .bin đúng chuẩn Header 64 bytes."""
    cfg = model.cfg
    metadata_path = PROCESSED_PATH / "config.json" if metadata_path is None else metadata_path
    vocab_path = MODEL_PATH / "vocab.bin" if vocab_path is None else vocab_path
    if cfg != KhoaiConfig.load_metadata(metadata_path, profile):
        raise ValueError("model config does not match prepared metadata")
    cfg.validate_vocab_file(vocab_path)
    with open(filepath, "wb") as f:
        f.write(cfg.pack_header(quant_type=cfg.QUANT_Q4_0))

        # Xuất các vector RMSNorm (float32)
        for layer in model.layers:
            f.write(layer.attn_norm.weight.detach().cpu().float().numpy().tobytes())
        for layer in model.layers:
            f.write(layer.ffn_norm.weight.detach().cpu().float().numpy().tobytes())
        f.write(model.norm.weight.detach().cpu().float().numpy().tobytes())

        # Xuất các ma trận lớn (Q4_0)
        f.write(quantize_tensor_q4_0(model.tok_embeddings.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.attn.wq.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.attn.wk.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.attn.wv.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.attn.wo.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.ffn.w_gate.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.ffn.w_up.weight, cfg.BLOCK_SIZE))
        for layer in model.layers:
            f.write(quantize_tensor_q4_0(layer.ffn.w_down.weight, cfg.BLOCK_SIZE))
