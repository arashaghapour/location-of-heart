import os
import tarfile
import urllib.request

DATA_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar"
DATA_DIR = "./"
DATASET_PATH = os.path.join(DATA_DIR, "Task02_Heart")

def prepare_dataset():
    if os.path.exists(DATASET_PATH):
        print(f"[INFO] Heart dataset found at '{DATASET_PATH}'. Ready for training.")
        return DATASET_PATH

    print("[INFO] Dataset not found. Starting automatic download pipeline...")
    os.makedirs(DATA_DIR, exist_ok=True)
    tar_path = os.path.join(DATA_DIR, "Task02_Heart.tar")

    try:
        print("[DOWNLOAD] Downloading dataset from MONAI/MSD repository...")
        urllib.request.urlretrieve(DATA_URL, tar_path)
        print("[SUCCESS] Download completed.")

        print("[EXTRACT] Extracting medical imaging files...")
        with tarfile.open(tar_path, 'r') as tar_ref:
            tar_ref.extractall(path=DATA_DIR)
        print("[SUCCESS] Extraction completed.")

        os.remove(tar_path)
        print("[CLEANUP] Temporary archive file removed.")
        
        return DATASET_PATH

    except Exception as e:
        print(f"[ERROR] An error occurred during data preparation: {e}")
        raise e