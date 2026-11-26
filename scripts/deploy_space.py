"""Deploy the web demo to a Hugging Face Space in one command.

Before the first run:
    1. Create a free account at https://huggingface.co
    2. Create a token with WRITE access: https://huggingface.co/settings/tokens
    3. Log in once:  hf auth login   (paste the token)

Then:
    python -m scripts.deploy_space

What it does:
    - creates the Space (Gradio SDK) if it doesn't exist
    - stores your LLM key as a Space *secret* (never uploaded as a file)
    - uploads only the files the app needs, with a Space-specific README
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import gradio
from huggingface_hub import HfApi

from rag.config import ROOT, settings
from rag.generate import Generator

FILES = ["app.py", "LICENSE"]
DIRS = ["rag"]
GITHUB_URL = "https://github.com/shaimaa204/jordan-labor-rag"

# Space requirements: CPU-only torch (much smaller/faster build than the default CUDA one);
# gradio itself is installed by the Space from sdk_version.
SPACE_REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
numpy>=1.26
rank_bm25>=0.2.2
pymupdf>=1.24
sentence-transformers>=3.0
openai>=1.40
python-dotenv>=1.0
"""

SPACE_README = """---
title: Jordanian Labor Law Assistant
emoji: ⚖️
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: {gradio_version}
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Arabic RAG over the Jordanian Labor Law, with citations
---

# ⚖️ Jordanian Labor Law Assistant

Ask questions about the Jordanian Labor Law in Arabic (formal or Jordanian dialect)
and get answers that cite the exact article.

Hybrid retrieval (BM25 + multilingual-e5 embeddings, weighted RRF) with LLM rewriting
of dialect questions. Retrieval MRR 0.827, Hit@5 94.5% on a 55-question evaluation set.

Code, evaluation and write-up: {github}

For educational purposes only. Not legal advice.
"""


def working_model() -> str:
    """Use the configured model if the provider still serves it, otherwise pick one."""
    gen = Generator(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    available = {m.id for m in gen.client.models.list().data}
    return settings.llm_model if settings.llm_model in available else gen.pick_available_model()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="jordan-labor-rag", help="Space name")
    args = ap.parse_args()

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face. Run:  hf auth login  (needs a WRITE token)")
    repo_id = f"{user}/{args.name}"

    model = working_model()
    print(f"Space: {repo_id}\nLLM model: {model}")

    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.add_space_secret(repo_id, "LLM_API_KEY", settings.llm_api_key)
    api.add_space_variable(repo_id, "LLM_BASE_URL", settings.llm_base_url)
    api.add_space_variable(repo_id, "LLM_MODEL", model)
    print("Secret LLM_API_KEY and variables set.")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for f in FILES:
            shutil.copy(ROOT / f, out / f)
        for d in DIRS:
            shutil.copytree(ROOT / d, out / d, ignore=shutil.ignore_patterns("__pycache__"))
        raw = out / "data" / "raw"
        raw.mkdir(parents=True)
        for p in settings.raw_dir.iterdir():
            if p.suffix.lower() in {".pdf", ".txt"}:
                shutil.copy(p, raw / p.name)
        (out / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")
        (out / "README.md").write_text(
            SPACE_README.format(gradio_version=gradio.__version__, github=GITHUB_URL),
            encoding="utf-8",
        )
        print("Uploading files...")
        api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="space",
                          commit_message="Deploy demo")

    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\nDone! The Space is building (first start takes a few minutes):\n{url}")


if __name__ == "__main__":
    main()
