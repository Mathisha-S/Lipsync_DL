
from huggingface_hub import HfApi

api = HfApi()

api.upload_file(
    path_or_fileobj="espnet/nets/scorer_interface.py",
    path_in_repo="espnet/nets/scorer_interface.py",
    repo_id="Sreevk/Lip-Reader",
    repo_type="space"
)

print("ESPnet scorer_interface.py uploaded!")
