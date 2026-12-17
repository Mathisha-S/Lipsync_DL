
from huggingface_hub import HfApi, login
from getpass import getpass

# Enter your Hugging Face token securely
token = getpass("Enter Hugging Face Write Token: ")

# Authenticate
login(token=token)

# Upload project
api = HfApi()

api.upload_folder(
    folder_path=r"C:\Users\Sree\Downloads\lipreader_new\lipreader_app",
    repo_id="Sreevk/Lip-Reader",
    repo_type="space",
    ignore_patterns=[
        "venv/**",
        "__pycache__/**",
        "*.pyc",
        ".env",
        ".git/**"
    ]
)

print("Project uploaded successfully!")
