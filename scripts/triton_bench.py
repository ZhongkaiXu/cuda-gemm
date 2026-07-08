#!/usr/bin/env python3
"""Optional Triton comparison scaffold.

This script intentionally keeps the Triton kernel as a TODO. The C++ benchmark
already compares custom CUDA kernels with cuBLAS; use this file when you are
ready to add a Triton implementation or call into an existing Triton matmul.
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Triton GEMM variants")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--backend",
        choices=("torch", "triton"),
        default="torch",
        help="Use torch.matmul now, or select triton after adding your kernel.",
    )
    return parser.parse_args()


def triton_matmul(_a, _b):
    raise NotImplementedError(
        "Add your Triton GEMM implementation here before using --backend triton."
    )


def main() -> None:
    args = parse_args()

    try:
        import torch
        import triton
    except ImportError as exc:
        raise SystemExit(
            "Install torch and triton to use this optional benchmark script."
        ) from exc

    a = torch.randn((args.m, args.k), device="cuda", dtype=torch.float32)
    b = torch.randn((args.k, args.n), device="cuda", dtype=torch.float32)

    if args.backend == "torch":
        kernel_name = "torch.matmul"

        def run():
            return torch.matmul(a, b)

    else:
        kernel_name = "triton_matmul"

        def run():
            return triton_matmul(a, b)

    try:
        for _ in range(args.warmup):
            run()
        torch.cuda.synchronize()

        avg_ms = triton.testing.do_bench(run, warmup=args.warmup, rep=args.iters)
    except NotImplementedError as exc:
        raise SystemExit(str(exc)) from exc

    ops = 2.0 * args.m * args.n * args.k
    print("backend,kernel,m,n,k,avg_ms,gflops")
    print(
        f"{args.backend},{kernel_name},{args.m},{args.n},{args.k},"
        f"{avg_ms:.6f},{ops / (avg_ms * 1.0e6):.3f}"
    )


if __name__ == "__main__":
    main()
