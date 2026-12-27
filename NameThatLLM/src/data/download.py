from pathlib import Path
import shutil

import kagglehub


COMPETITION = "name-that-llm"

EXTERNAL_DATASETS = {
    "open_pool": "crtproduction/name-that-llm-open-pool",
    "answer_groups": "aryanawasthiteykik/ntl-answer-groups",
    "synthetic_v1": "lxdlxdlxd/ntl-synth-generations-v1",
    "extended": "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_competition():
    destination = DATA_DIR / "competition"

    path = Path(
        kagglehub.competition_download(COMPETITION)
    )

    shutil.copytree(path, destination, dirs_exist_ok=True)

    print(f"Competition dataset downloaded to: {destination}")


def download_external():
    for name, handle in EXTERNAL_DATASETS.items():
        destination = DATA_DIR / "external" / name

        path = Path(
            kagglehub.dataset_download(handle)
        )

        shutil.copytree(path, destination, dirs_exist_ok=True)

        print(f"External dataset downloaded to: {destination}")


def download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    download_competition()
    download_external()


if __name__ == "__main__":
    download()