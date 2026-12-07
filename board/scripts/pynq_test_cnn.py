#!/usr/bin/env python3
"""Load the opt_v2 overlay on KR260 and check 12 golden samples bit-exact."""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

try:
    from pynq import Overlay, allocate
except ImportError as e:
    sys.exit(f"pynq is required on the board: {e}")

ADDR_AP_CTRL = 0x00
ADDR_IN_R = 0x10
ADDR_OUT_R = 0x1c

IMG = 64
FC_OUT = 6
IN_ELEMS = IMG * IMG
INPUT_Q16_F = 14


def load_f32(path: Path, n: int) -> np.ndarray:
    raw = path.read_bytes()
    return np.asarray(struct.unpack("<" + "f" * n, raw[: n * 4]), dtype=np.float32)


def load_i16(path: Path, n: int) -> np.ndarray:
    raw = path.read_bytes()
    return np.asarray(struct.unpack("<" + "h" * n, raw[: n * 2]), dtype=np.int16)


def quantize_input(x: np.ndarray) -> np.ndarray:
    # Same as cnn_tb.cpp: AP_RND + AP_SAT to int16, F=14.
    v = np.floor(x.astype(np.float64) * (1 << INPUT_Q16_F) + 0.5)
    return np.clip(v, -32768, 32767).astype(np.int16)


def write_u64(ip, offset: int, addr: int) -> None:
    ip.write(offset, int(addr) & 0xFFFFFFFF)
    ip.write(offset + 4, (int(addr) >> 32) & 0xFFFFFFFF)


def run_once(ip, in_buf, out_buf) -> None:
    write_u64(ip, ADDR_IN_R, in_buf.device_address)
    write_u64(ip, ADDR_OUT_R, out_buf.device_address)
    ip.write(ADDR_AP_CTRL, 0x1)
    while (ip.read(ADDR_AP_CTRL) & 0x2) == 0:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default="cnn_opt_v2.bit")
    ap.add_argument("--export", default="export", type=Path)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--timed", type=int, default=50)
    args = ap.parse_args()

    if not args.export.is_dir():
        sys.exit(f"export dir not found: {args.export}")

    print(f"Loading overlay {args.bit} ...")
    ol = Overlay(str(args.bit))
    if hasattr(ol, "cnn_inference_0"):
        ip = ol.cnn_inference_0
    else:
        keys = [k for k in ol.ip_dict if "cnn" in k.lower()]
        if not keys:
            sys.exit(f"no cnn IP in overlay; ips={list(ol.ip_dict)}")
        ip = getattr(ol, keys[0])
        print(f"using IP {keys[0]}")

    in_buf = allocate(shape=(IN_ELEMS,), dtype=np.int16)
    out_buf = allocate(shape=(FC_OUT,), dtype=np.int16)

    mismatches = 0
    correct = 0
    for s in range(12):
        xin = quantize_input(load_f32(args.export / f"sample_{s:03d}_input_f32.bin", IN_ELEMS))
        golden = load_i16(args.export / f"sample_{s:03d}_logits_q16.bin", FC_OUT)

        in_buf[:] = xin
        in_buf.flush()
        out_buf.fill(0)
        out_buf.flush()
        run_once(ip, in_buf, out_buf)
        out_buf.invalidate()
        got = np.array(out_buf, dtype=np.int16)

        diff = int(np.max(np.abs(got.astype(np.int32) - golden.astype(np.int32))))
        pred = int(np.argmax(got))
        gpred = int(np.argmax(golden))
        if pred == gpred:
            correct += 1
        if diff != 0:
            mismatches += 1
            print(f"sample {s:02d}: FAIL max|diff|={diff} got={got.tolist()} exp={golden.tolist()}")
        else:
            print(f"sample {s:02d}: ok  pred={pred}")

    in_buf[:] = quantize_input(load_f32(args.export / "sample_000_input_f32.bin", IN_ELEMS))
    in_buf.flush()
    for _ in range(args.warmup):
        run_once(ip, in_buf, out_buf)
    t0 = time.perf_counter()
    for _ in range(args.timed):
        run_once(ip, in_buf, out_buf)
    ms = (time.perf_counter() - t0) * 1000.0 / args.timed
    print(f"timed {args.timed} inferences: {ms:.3f} ms/image (includes PS handoff)")
    print(f"{correct}/12 classified correctly, {mismatches} samples with element mismatches")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
