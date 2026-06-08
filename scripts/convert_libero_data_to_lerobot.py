"""
Minimal example script for converting a dataset to LeRobot format.

We use the Libero dataset (stored in RLDS) for this example, but it can be easily
modified for any other data you have saved in a custom format.

Usage:
python scripts/convert_libero_data_to_lerobot.py

Or with custom paths:
python scripts/convert_libero_data_to_lerobot.py --data_dir /path/to/input/data --output_dir /path/to/output/dir

If you want to push your dataset to the Hugging Face Hub, you can use the following command:
python scripts/convert_libero_data_to_lerobot.py --push_to_hub

Note: to run the script, you need to install tensorflow_datasets:
`pip install tensorflow tensorflow_datasets`

Default paths:
- Input data: /ssd/section/cosmos-predict2/Genie-Envisioner/datasets/modified_libero_rlds
- Output dataset: /ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_openpi

You can download the raw Libero datasets from https://huggingface.co/datasets/openvla/modified_libero_rlds
Running this conversion script will take approximately 30 minutes.
"""

import shutil
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import tensorflow_datasets as tfds
import tyro

REPO_NAME = "libero_openpi"  # Name of the output dataset
RAW_DATASET_NAMES = [
    # "libero_10_no_noops",
    "libero_goal_no_noops",
    # "libero_object_no_noops",
    # "libero_spatial_no_noops",
]  # For simplicity we will combine multiple Libero datasets into one training dataset


def main(
    data_dir: str = "/ssd/section/cosmos-predict2/Genie-Envisioner/datasets/modified_libero_rlds",
    output_dir: str = "/ssd/section/cosmos-predict2/Genie-Envisioner/datasets/libero_openpi",
    *,
    push_to_hub: bool = False
):
    # Clean up any existing dataset in the output directory
    output_path = Path(output_dir)
    if output_path.exists():
        print(f"Removing existing directory: {output_path}")
        shutil.rmtree(output_path)
    
    # Ensure parent directory exists (LeRobotDataset.create will create the final directory)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create LeRobot dataset, define features to store
    # OpenPi assumes that proprio is stored in `state` and actions in `action`
    # LeRobot assumes that dtype of image data is `image`
    dataset = LeRobotDataset.create(
        repo_id=str(output_path),
        robot_type="panda",
        fps=10,
        features={
            "image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    # Loop over raw Libero datasets and write episodes to the LeRobot dataset
    # You can modify this for your own data format
    for raw_dataset_name in RAW_DATASET_NAMES:
        raw_dataset = tfds.load(raw_dataset_name, data_dir=data_dir, split="train")
        for episode in raw_dataset:
            for step in episode["steps"].as_numpy_iterator():
                dataset.add_frame(
                    {
                        "image": step["observation"]["image"],
                        "wrist_image": step["observation"]["wrist_image"],
                        "state": step["observation"]["state"],
                        "actions": step["action"],
                        "task": step["language_instruction"].decode(),
                    }
                )
            dataset.save_episode()

    # Optionally push to the Hugging Face Hub
    if push_to_hub:
        dataset.push_to_hub(
            tags=["libero", "panda", "rlds"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)