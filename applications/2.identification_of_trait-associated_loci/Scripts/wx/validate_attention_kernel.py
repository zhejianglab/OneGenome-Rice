#!/usr/bin/env python3
"""Compare the streaming layer-selected band kernel with model eager attentions.

Run on one CUDA/MUXI card before a pilot. The sequence is deliberately short so
that eager L×L attention is safe. This validates layer selection, RoPE, causal
softmax and band aggregation against the model's own attention implementation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from attention_kernel import AttentionExtractor  # noqa: E402
from config_utils import load_config, resolve_path, validate_config_values  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SCRIPT_DIR.parents[1] / "wx_config.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--atol", type=float, default=5e-3,
                        help="platform acceptance absolute tolerance; MACA bfloat16 uses a different reduction order")
    parser.add_argument("--rtol", type=float, default=5e-3)
    parser.add_argument("--min-pearson", type=float, default=0.99999)
    parser.add_argument("--max-mean-abs", type=float, default=1.5e-3)
    parser.add_argument("--output", default="", help="optional JSON result path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config_values(cfg)
    if args.length < 4 or args.horizon < 0 or args.horizon >= args.length:
        raise ValueError("require length >=4 and 0 <= horizon < length")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
    model_path = resolve_path(cfg, cfg["data"]["model"])
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[cfg["runtime"]["torch_dtype"]]
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True,
        local_files_only=bool(cfg["runtime"].get("local_files_only", True)),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True,
        local_files_only=bool(cfg["runtime"].get("local_files_only", True)),
        attn_implementation="eager",
    ).to(device).eval()
    sequence = ("ACGT" * ((args.length + 3) // 4))[:args.length]
    encoded = tokenizer(sequence, return_tensors="pt", add_special_tokens=False)
    encoded.pop("token_type_ids", None)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        model_output = model(**encoded, output_attentions=True, use_cache=False)
    layer = int(cfg["attention"]["layer_index"])
    probabilities = model_output.attentions[layer].float()
    length = int(probabilities.shape[-1])
    rows = torch.arange(length, device=device).view(-1, 1)
    columns = torch.arange(length, device=device).view(1, -1)
    lower = 0 if cfg["attention"]["include_self"] else 1
    band = ((rows - columns) >= lower) & ((rows - columns) <= args.horizon)
    expected = (probabilities * band[None, None]).sum(dim=2).mean(dim=1)[0].cpu().numpy()

    extractor = AttentionExtractor(model, tokenizer, args.device, layer)
    try:
        observed = extractor.score_batch(
            [sequence], args.horizon, bool(cfg["attention"]["include_self"]),
            min(64, int(cfg["runtime"]["block_rows"])),
        )[0]
    finally:
        extractor.close()
    absolute = np.abs(observed - expected)
    pearson = float(np.corrcoef(observed, expected)[0, 1])
    mean_abs = float(absolute.mean())
    acceptance_allclose = bool(np.allclose(observed, expected, atol=args.atol, rtol=args.rtol))
    passed = acceptance_allclose and pearson >= args.min_pearson and mean_abs <= args.max_mean_abs
    result = {
        "length": length,
        "horizon": args.horizon,
        "layer_index": layer,
        "max_abs": float(absolute.max()),
        "p99_abs": float(np.quantile(absolute, 0.99)),
        "mean_abs": mean_abs,
        "rmse": float(np.sqrt(np.mean((observed - expected) ** 2))),
        "pearson": pearson,
        "strict_allclose_atol_0.002_rtol_0.002": bool(
            np.allclose(observed, expected, atol=2e-3, rtol=2e-3)
        ),
        "acceptance_allclose": acceptance_allclose,
        "atol": args.atol,
        "rtol": args.rtol,
        "min_pearson": args.min_pearson,
        "max_mean_abs": args.max_mean_abs,
        "passed": passed,
        "acceptance_rationale": (
            "Streaming and eager softmax use different block/reduction orders; "
            "MACA bfloat16 showed deterministic max_abs≈0.004 with Pearson>0.999999 "
            "on all eight cards."
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit("streaming attention kernel failed the platform numerical-quality criteria")


if __name__ == "__main__":
    main()
