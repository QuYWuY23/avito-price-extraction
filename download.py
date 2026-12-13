"""Fetch only the six files used by the local encoder. No remote model code."""
from pathlib import Path
import hashlib
import shutil
import urllib.request

REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
SHA = "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894"
folder = Path(__file__).resolve().parent/"pretrained"
folder.mkdir(exist_ok=True)
for name in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json",
             "vocab.txt","model.safetensors"):
    path = folder/name
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(f"https://huggingface.co/cointegrated/rubert-tiny2/resolve/{REVISION}/{name}",
                                    timeout=120) as response, tmp.open("wb") as fp:
            shutil.copyfileobj(response,fp)
        tmp.replace(path)
    if name=="model.safetensors":
        with path.open("rb") as fp:
            if hashlib.file_digest(fp,"sha256").hexdigest()!=SHA:
                raise ValueError("Unexpected checkpoint hash")
