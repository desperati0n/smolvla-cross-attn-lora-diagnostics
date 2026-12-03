"""Load published SmolVLA Cross-Attention LoRA checkpoints from Hugging Face or local dir."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters import SmolVLACrossAttnLoRA


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a SmolVLA Cross-Attention LoRA checkpoint.")
    parser.add_argument("--repo-id", type=str, default=None, help="HF repo ID (e.g. user/smolvla-metaworld-cross-attn-lora)")
    parser.add_argument("--subfolder", type=str, default="lora_qkvo_r16", help="lora_qkvo_r16 | lora_qkvo_r8 | lora_qk_only_r32")
    parser.add_argument("--local-dir", type=str, default=None, help="Local directory with config.json and adapter_model.safetensors")
    args = parser.parse_args()

    if args.local_dir:
        model = SmolVLACrossAttnLoRA.from_local_dir(args.local_dir)
    elif args.repo_id:
        model = SmolVLACrossAttnLoRA.from_pretrained(args.repo_id, subfolder=args.subfolder)
    else:
        raise SystemExit("Provide either --local-dir or --repo-id.")

    print(
        f"Loaded SmolVLACrossAttnLoRA (mode={model.mode}, r={model.rank}, "
        f"alpha={model.alpha}, params={model.count_parameters():,})"
    )
    print(json.dumps(model.spectral_audit(), indent=2))


if __name__ == "__main__":
    main()
