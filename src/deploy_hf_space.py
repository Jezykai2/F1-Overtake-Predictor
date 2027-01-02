import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi

from src.export_onnx import export_all

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_static_space_readme(model_repo_id: str) -> str:
    return f"""---
title: F1 Overtake Predictor
emoji: 🏁
colorFrom: red
colorTo: gray
sdk: static
pinned: false
license: mit
models:
  - {model_repo_id}
---

# F1 Overtake Predictor — Interactive ONNX Demo

Zero-backend browser demo powered by **ONNX Runtime Web** running all 4 PyTorch architectures (3 seeds each, 12 calibrated networks + 50/50 `GRU + MLP` Hybrid) directly on your device.

- **Model weights:** [{model_repo_id}](https://huggingface.co/{model_repo_id})
- **Source code:** [github.com/Jezykai2/f1-overtake-predictor](https://github.com/Jezykai2/f1-overtake-predictor)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Publikuje darmowy HF Static Space z modelem ONNX.")
    parser.add_argument(
        "--space-id",
        default="Jezyk43/f1-overtake-predictor",
        help="Docelowy adres HF Space",
    )
    parser.add_argument(
        "--model-repo-id",
        default="Jezyk43/f1-overtake-predictor",
        help="Repozytorium wag modelu na Hugging Face",
    )
    parser.add_argument(
        "--rebuild-onnx",
        action="store_true",
        help="Wymusza ponowny eksport pliku ONNX przed wysyłką",
    )
    args = parser.parse_args()

    stage_dir = ROOT_DIR / "results" / "hf_space_static"
    index_src = ROOT_DIR / "web" / "index.html"
    if not index_src.exists():
        raise FileNotFoundError(f"Brak pliku {index_src}")

    if args.rebuild_onnx or not (stage_dir / "f1_overtake_predictor.onnx").exists():
        export_all(stage_dir)

    shutil.copy2(index_src, stage_dir / "index.html")
    (stage_dir / "README.md").write_text(build_static_space_readme(args.model_repo_id), encoding="utf-8")

    api = HfApi()
    user_info = api.whoami()
    print(f"Zalogowano na Hugging Face jako: {user_info.get('name', 'unknown')}")

    api.create_repo(
        repo_id=args.space_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=args.space_id,
        repo_type="space",
        commit_message="Deploy static ONNX WebAssembly F1 Overtake Predictor demo",
    )
    print(f"\nGOTOWE! Darmowy Static Space stoi pod adresem: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()