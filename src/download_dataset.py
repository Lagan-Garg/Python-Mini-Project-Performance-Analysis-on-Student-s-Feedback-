from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve


DATA_URLS = {
    "train.txt": "https://raw.githubusercontent.com/yhua219/edurabsa_dataset_and_annotation_tool/main/experiment_data_and_scripts/PyABSA_models/my_experiment/__TRAINING_RECORD_AND_DATA/integrated_datasets/apc_datasets/999.EDURABSA/train.txt",
    "dev.txt": "https://raw.githubusercontent.com/yhua219/edurabsa_dataset_and_annotation_tool/main/experiment_data_and_scripts/PyABSA_models/my_experiment/__TRAINING_RECORD_AND_DATA/integrated_datasets/apc_datasets/999.EDURABSA/dev.txt",
    "test.txt": "https://raw.githubusercontent.com/yhua219/edurabsa_dataset_and_annotation_tool/main/experiment_data_and_scripts/PyABSA_models/my_experiment/__TRAINING_RECORD_AND_DATA/integrated_datasets/apc_datasets/999.EDURABSA/test.txt",
}


def main() -> None:
    target_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in DATA_URLS.items():
        out_path = target_dir / filename
        print(f"Downloading {filename} ...")
        urlretrieve(url, out_path)
        print(f"Saved to {out_path}")

    print("Dataset download completed.")


if __name__ == "__main__":
    main()
