from pathlib import Path
import shutil

import kagglehub


COMPETITION = "name-that-llm"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    path = Path(kagglehub.competition_download(COMPETITION))

    shutil.copytree(path, DATA_DIR, dirs_exist_ok=True)

    print(f"Dataset downloaded to: {DATA_DIR}")


if __name__ == "__main__":
    download()