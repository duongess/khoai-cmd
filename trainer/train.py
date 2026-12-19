import argparse
from contextlib import nullcontext
import json
import math
import os
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
import torch
from config import KhoaiConfig, PROCESSED_PATH, MODEL_PATH, TOKENIZER_JSON_PATH
from data.manifest import verify_manifest
from data.prepare_corpus import encode_sft_sample, load_records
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
                  indices, pad_id: int = 0):
    # Lay nguyen ven tung mau SFT (khong cat ngang context), y da gan -100 cho phan prompt
    ix = [next(indices) for _ in range(batch_size)]
    rows_x = x_data[ix]
    rows_y = y_data[ix]
    lengths = np.count_nonzero(rows_x != pad_id, axis=1)
    width = max(1, int(lengths.max()))
    x = torch.from_numpy(rows_x[:, :width].astype(np.int64))
    y = torch.from_numpy(rows_y[:, :width].astype(np.int64))
    return x.to(device), y.to(device)


def evaluate_sft(model: KhoaiLM, x_data: np.ndarray, y_data: np.ndarray,
                 batch_size: int, device: torch.device, amp_dtype: torch.dtype) -> float:
    model.eval()
    weighted_loss = 0.0
    tokens = 0
    with torch.no_grad():
        for start in range(0, len(x_data), batch_size):
            end = min(start + batch_size, len(x_data))
            x, y = get_batch_sft(x_data, y_data, end - start, device, iter(range(start, end)))
            with (torch.amp.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()):
                _, loss = model(x, y)
            count = int((y != -100).sum().item())
            weighted_loss += float(loss.item()) * count
            tokens += count
    model.train()
    if not tokens:
        raise ValueError("SFT validation set has no supervised tokens")
    return weighted_loss / tokens


def evaluate_pretrain(model: KhoaiLM, data: np.ndarray, seq_len: int,
                      device: torch.device, amp_dtype: torch.dtype) -> float:
    model.eval()
    weighted_loss = 0.0
    tokens = 0
    with torch.no_grad():
        for start in range(0, len(data) - 1, seq_len):
            length = min(seq_len, len(data) - start - 1)
            x = torch.from_numpy(np.asarray(data[start:start + length], dtype=np.int64).copy()).unsqueeze(0).to(device)
            y = torch.from_numpy(np.asarray(data[start + 1:start + length + 1], dtype=np.int64).copy()).unsqueeze(0).to(device)
            with (torch.amp.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()):
                _, loss = model(x, y)
            weighted_loss += float(loss.item()) * length
            tokens += length
    model.train()
    if not tokens:
        raise ValueError("pretraining validation stream is too short")
    return weighted_loss / tokens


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
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--model-dir", type=Path, default=MODEL_PATH)
    parser.add_argument("--tokenizer-json", type=Path, default=TOKENIZER_JSON_PATH)
    parser.add_argument("--run-name", default=os.environ.get("RUN_NAME", ""))
    args = parser.parse_args()
    if args.grad_accum < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--grad-accum and --batch-size must be positive")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("--run-name must be a single directory name")
    data_dir, model_dir, tokenizer_json = args.data_dir, args.model_dir, args.tokenizer_json
    checkpoint_dir = model_dir / args.run_name if args.run_name else model_dir

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    profile = args.profile if args.profile else ("prod" if has_cuda else "dev")

    if args.data:
        from data.prepare_corpus import build_dataset
        build_dataset(args.data, profile, args.keep_tokenizer, data_dir=data_dir,
                      model_dir=model_dir, tokenizer_json=tokenizer_json)

    verify_manifest(data_dir, model_dir, tokenizer_json)

    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    cfg = KhoaiConfig.load_metadata(data_dir / "config.json", profile)
    cfg.validate_vocab_file(model_dir / "vocab.bin")

    model = KhoaiLM(cfg).to(device)
    model.gradient_checkpointing = args.gradient_checkpointing

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    pt_out = checkpoint_dir / f"khoai_{profile}.pt"
    bin_out = checkpoint_dir / f"khoai_{profile}.bin"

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
            tokenizer = Tokenizer.from_file(str(tokenizer_json))
            if tokenizer.get_vocab_size() != cfg.vocab_size:
                raise ValueError("tokenizer does not match the active profile")
            pad_id = tokenizer.token_to_id("<|pad|>")
            if pad_id is None:
                raise ValueError("tokenizer lacks <|pad|>")

            def encode_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
                rows = load_records([path])
                x_rows = np.empty((len(rows), cfg.max_seq_len), dtype=np.uint16)
                y_rows = np.empty((len(rows), cfg.max_seq_len), dtype=np.int32)
                for index, row in enumerate(rows):
                    x_rows[index], y_rows[index] = encode_sft_sample(
                        tokenizer, row, cfg.max_seq_len, pad_id)
                return x_rows, y_rows

            x_data, y_data = encode_file(data_dir / "train.jsonl")
            val_x, val_y = encode_file(data_dir / "val.jsonl")
            val_copy = (encode_file(data_dir / "val_copy.jsonl")
                        if (data_dir / "val_copy.jsonl").exists() else None)
            train_count = len(x_data)
        else:
            train_path = data_dir / "train.bin"
            val_path = data_dir / "val.bin"
            if not train_path.exists() or not val_path.exists():
                raise FileNotFoundError("missing train.bin or val.bin; prepare data first")
            train_data = np.memmap(train_path, dtype=np.uint16, mode="r")
            val_data = np.memmap(val_path, dtype=np.uint16, mode="r")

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
        best_val_loss = math.inf
        best_epoch = 0
        if args.mode == "sft":
            permutation = np.random.permutation(train_count)
            sft_offset = 0
            epoch = 1
        else:
            steps_per_epoch = max(1, math.ceil(len(train_data) / (batch_size * cfg.max_seq_len * args.grad_accum)))
        for step in range(1, args.steps + 1):
            t0 = time.time()
            current_lr = scheduled_lr(lr, step, args.steps)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            microbatches = (min(args.grad_accum, math.ceil((train_count - sft_offset) / batch_size))
                            if args.mode == "sft" else args.grad_accum)
            for _ in range(microbatches):
                if args.mode == "sft":
                    batch_indices = permutation[sft_offset:sft_offset + batch_size]
                    sft_offset += len(batch_indices)
                    x, y = get_batch_sft(x_data, y_data, len(batch_indices), device, iter(batch_indices))
                else:
                    x, y = get_batch_pretrain(train_data, batch_size, cfg.max_seq_len, device)
                with (torch.amp.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()):
                    logits, loss = model(x, y)
                total_loss += loss.item() / microbatches
                scaler.scale(loss / microbatches).backward()
                del x, y, logits, loss

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ema_loss = total_loss if ema_loss is None else 0.95 * ema_loss + 0.05 * total_loss
            dt = (time.time() - t0) * 1000
            print(f"Step {step:04d}/{args.steps:04d} | Loss: {total_loss:.4f} | "
                  f"EMA Loss: {ema_loss:.4f} | LR: {current_lr:.2e} | Time: {dt:.1f}ms")

            epoch_end = (sft_offset == train_count if args.mode == "sft"
                         else step % steps_per_epoch == 0)
            if epoch_end or step == args.steps:
                current_epoch = epoch if args.mode == "sft" else math.ceil(step / steps_per_epoch)
                val_loss = (evaluate_sft(model, val_x, val_y, batch_size, device, amp_dtype)
                            if args.mode == "sft" else
                            evaluate_pretrain(model, val_data, cfg.max_seq_len, device, amp_dtype))
                print(f"Epoch {current_epoch:04d} | Val Loss: {val_loss:.4f}"
                      + (" (partial)" if not epoch_end else ""))
                if args.mode == "sft" and val_copy is not None:
                    copy_loss = evaluate_sft(model, *val_copy, batch_size, device, amp_dtype)
                    print(f"Epoch {current_epoch:04d} | Val Copy Loss: {copy_loss:.4f}"
                          + (" (partial)" if not epoch_end else ""))
                if val_loss < best_val_loss:
                    best_val_loss, best_epoch = val_loss, current_epoch
                    torch.save(model.state_dict(), pt_out)
                    print(f"[INFO] Best checkpoint: epoch {best_epoch}, val loss {best_val_loss:.4f}")
                if args.mode == "sft" and epoch_end and step < args.steps:
                    epoch += 1
                    permutation = np.random.permutation(train_count)
                    sft_offset = 0

        model.load_state_dict(torch.load(pt_out, map_location=device, weights_only=True))
        print(f"[INFO] Exporting best epoch {best_epoch} (val loss {best_val_loss:.4f})")

    else:
        torch.save(model.state_dict(), pt_out)
    # Xuat Q4_0 tu ban sao float CPU de on dinh va nhat quan giua CPU/GPU
    model_for_export = KhoaiLM(cfg)
    model_for_export.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    export_to_bin(model_for_export, str(bin_out), data_dir / "config.json",
                  model_dir / "vocab.bin", profile=profile)

    size_mb = bin_out.stat().st_size / (1024 * 1024)
    print(f"[DONE] Da luu mo hinh tai {bin_out} ({size_mb:.2f} MB) va {pt_out}")


if __name__ == "__main__":
    install_excepthook()
    main()
