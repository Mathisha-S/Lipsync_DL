
from huggingface_hub import HfApi

api = HfApi()

api.upload_file(
    path_or_fileobj="requirements.txt",
    path_in_repo="requirements.txt",
    repo_id="Sreevk/Lip-Reader",
    repo_type="space"
)

print("requirements.txt uploaded successfully!")
