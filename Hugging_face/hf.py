from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
# login()

# Push your dataset files
upload_folder(folder_path=r"C:\Users\newch\Downloads\data", repo_id="MrNaveen/HybridBrain", repo_type="dataset")
