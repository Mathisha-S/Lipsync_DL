"""Make sure the model weights are on disk. Never crashes the app: returns whatever is available.

Order of sources for the pretrained Auto-AVSR model (models/vsr_trlrs3vox2_base.pth):
  1. the file already exists (e.g. you copied it in before building the image)  <- most reliable
  2. env WEIGHTS_URL  - any direct download link (e.g. a Hugging Face model repo file URL)
  3. Google Drive via gdown (file id below, from the Auto-AVSR README) - may hit Drive's download quota
Your own fine-tuned weights: put them at models/finetuned.pth and/or models/blur_aware.pth, or set
FINETUNED_URL / BLUR_AWARE_URL.
"""
import os
import urllib.request

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
GDRIVE_ID = "1shcWXUK2iauRhW9NbwCc25FjU1CoMm8i"  # vsr_trlrs3vox2_base.pth (Auto-AVSR model zoo)
MIN_BYTES = 100_000_000  # real checkpoints are ~1 GB; anything smaller is an error page


def _ok(p):
    return os.path.exists(p) and os.path.getsize(p) > MIN_BYTES


def _fetch(url, dest):
    print(f"Downloading {dest} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:
        print("download failed:", e, flush=True)
        if os.path.exists(dest):
            os.remove(dest)


def ensure_weights():
    os.makedirs(MODELS, exist_ok=True)
    specs = {
        "pretrained": ("vsr_trlrs3vox2_base.pth", os.environ.get("WEIGHTS_URL"), GDRIVE_ID),
        "finetuned": ("finetuned.pth", os.environ.get("FINETUNED_URL"), None),
        "blur_aware": ("blur_aware.pth", os.environ.get("BLUR_AWARE_URL"), None),
    }
    found = {}
    for name, (fn, url, gid) in specs.items():
        path = os.path.join(MODELS, fn)
        if not _ok(path) and url:
            _fetch(url, path)
        if not _ok(path) and gid:
            try:
                import gdown
                gdown.download(id=gid, output=path, quiet=False)
            except Exception as e:
                print("gdown failed:", e, flush=True)
        if _ok(path):
            found[name] = path
        elif os.path.exists(path):
            os.remove(path)
    return found


if __name__ == "__main__":
    print(ensure_weights())
