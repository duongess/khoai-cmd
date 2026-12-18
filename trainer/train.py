import argparse
from contextlib import nullcontext
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from config import KhoaiConfig, PROCESSED_PATH, MODEL_PATH
from emend_reporter import install_excepthook
from model.architecture import KhoaiLM
from model.quantize_q4 import export_to_bin


def get_batch_pretrain(data: np.ndarray, batch_size: int, seq_len: int, device: str):
    # Neu du lieu ngan hon seq_len + 1, nhan ban mang cho du do dai toi thieu
    if len(data) <= seq_len + 1:
        repeat_times = ((seq_len + 2) // max(1, len(data))) + 1
        data = np.tile(data, repeat_times)

    ix = torch.randint(len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i : i + seq_len]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + seq_len]).astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def shuffled_sft_indices(num_samples: int):
    while True:
        yield from np.random.permutation(num_samples)


def get_batch_sft(x_data: np.ndarray, y_data: np.ndarray, batch_size: int, device: str,
                  indices):
    # Lay nguyen ven tung mau SFT (khong cat ngang context), y da gan -100 cho phan prompt
    ix = [next(indices) for _ in range(batch_size)]
    x = torch.from_numpy(x_data[ix].astype(np.int64))
    y = torch.from_numpy(y_data[ix].astype(np.int64))
    return x.to(device), y.to(device)


def scheduled_lr(target_lr: float, step: int, total_steps: int) -> float:
    warmup_steps = min(100, max(1, math.ceil(total_steps * 0.05)))
    if step <= warmup_steps:
        return target_lr * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return target_lr * (0.1 + 0.9 * cosine)


def main():
    parser = argparse.ArgumentParser(description="KhoaiLM Trainer & Exporter")
    parser.add_argument("--profile", type=str, default=None, choices=KhoaiConfig.PROFILES)
    parser.add_argument("--mode", type=str, default="pretrain", choices=["pretrain", "sft"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Nap lai checkpoint .pt de train tiep")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--data", nargs="+", type=Path, help="generic instruction JSONL files")
    parser.add_argument("--keep-tokenizer", action="store_true")
    args = parser.parse_args()
    if args.grad_accum < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--grad-accum and --batch-size must be positive")

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    profile = args.profile if args.profile else ("prod" if has_cuda else "dev")

    if args.data:
        from data.prepare_corpus import build_dataset
        build_dataset(args.data, profile, args.keep_tokenizer)

    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    cfg = KhoaiConfig.load_metadata(PROCESSED_PATH / "config.json", profile)
    cfg.validate_vocab_file(MODEL_PATH / "vocab.bin")

    model = KhoaiLM(cfg).to(device)
    model.gradient_checkpointing = args.gradient_checkpointing

    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    pt_out = MODEL_PATH / f"khoai_{profile}.pt"
    bin_out = MODEL_PATH / f"khoai_{profile}.bin"

    # Nap trong so cu neu co co --resume
    if args.resume:
        if pt_out.exists():
            state_dict = torch.load(pt_out, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            print(f"[INFO] Da nap checkpoint cu tu {pt_out}")
        else:
            print(f"[WARN] Checkpoint {pt_out} not found; training from random weights.", file=sys.stderr)

    print(f"[INFO] Profile: {profile} | Mode: {args.mode} | Tham so: {model.count_parameters():,} | Thiet bi: {device}")

    if not args.export_only and args.steps > 0:
        if args.mode == "sft":
            sft_x_path = PROCESSED_PATH / "sft_x.bin"
            sft_y_path = PROCESSED_PATH / "sft_y.bin"
            if not sft_x_path.exists() or not sft_y_path.exists():
                raise FileNotFoundError(f"Chua co {sft_x_path} hoac {sft_y_path}.")
            # Reshape theo ma tran [so_mau, max_seq_len]
            x_raw = np.memmap(sft_x_path, dtype=np.uint16, mode="r")
            y_raw = np.memmap(sft_y_path, dtype=np.int32, mode="r")
            num_samples = len(x_raw) // cfg.max_seq_len
            if num_samples == 0:
                raise ValueError("SFT dataset has no complete samples")
            x_data = x_raw[: num_samples * cfg.max_seq_len].reshape(num_samples, cfg.max_seq_len)
            y_data = y_raw[: num_samples * cfg.max_seq_len].reshape(num_samples, cfg.max_seq_len)
            sft_indices = shuffled_sft_indices(num_samples)
        else:
            train_path = PROCESSED_PATH / "train.bin"
            if not train_path.exists():
                raise FileNotFoundError(f"Chua co {train_path}. Hay chay script chuan bi du lieu truoc.")
            train_data = np.memmap(train_path, dtype=np.uint16, mode="r")

        # Giam learning rate khi fine-tune SFT de tranh quen kien thuc nen
        lr = args.lr if args.mode == "pretrain" else min(args.lr, 1e-4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, foreach=False)
        if args.batch_size is not None:
            batch_size = args.batch_size
        else:
            batch_size = 1 if profile.startswith("cmd") else (32 if device.type == "cuda" else (4 if profile == "prod" else 2))
        amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)

        model.train()
        ema_loss = None
        for step in range(1, args.steps + 1):
            t0 = time.time()
            current_lr = scheduled_lr(lr, step, args.steps)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for _ in range(args.grad_accum):
                if args.mode == "sft":
                    x, y = get_batch_sft(x_data, y_data, batch_size, device, sft_indices)
                else:
                    x, y = get_batch_pretrain(train_data, batch_size, cfg.max_seq_len, device)
                with (torch.amp.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()):
                    logits, loss = model(x, y)
                total_loss += loss.item() / args.grad_accum
                scaler.scale(loss / args.grad_accum).backward()
                del x, y, logits, loss

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ema_loss = total_loss if ema_loss is None else 0.95 * ema_loss + 0.05 * total_loss
            dt = (time.time() - t0) * 1000
            print(f"Step {step:04d}/{args.steps:04d} | Loss: {total_loss:.4f} | "
                  f"EMA Loss: {ema_loss:.4f} | LR: {current_lr:.2e} | Time: {dt:.1f}ms")

    torch.save(model.state_dict(), pt_out)
    # Xuat Q4_0 tu ban sao float CPU de on dinh va nhat quan giua CPU/GPU
    model_for_export = KhoaiLM(cfg)
    model_for_export.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    export_to_bin(model_for_export, str(bin_out), profile=profile)

    size_mb = bin_out.stat().st_size / (1024 * 1024)
    print(f"[DONE] Da luu mo hinh tai {bin_out} ({size_mb:.2f} MB) va {pt_out}")


if __name__ == "__main__":
    install_excepthook()
    main()
