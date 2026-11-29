import os
import pandas as pd
from sklearn.model_selection import train_test_split


def load_metadata(dataset_dir):
    metadata = pd.read_csv(os.path.join(dataset_dir, "HAM10000_metadata"))

    image_dirs = [
        os.path.join(dataset_dir, "HAM10000_images_part_1"),
        os.path.join(dataset_dir, "HAM10000_images_part_2"),
    ]

    def find_image_path(image_id):
        for image_dir in image_dirs:
            image_path = os.path.join(image_dir, f"{image_id}.jpg")
            if os.path.exists(image_path):
                return image_path
        raise FileNotFoundError(f"No image found for {image_id}")

    metadata["image_path"] = metadata["image_id"].map(find_image_path)
    return metadata


def split_dataset(metadata, train_ratio, val_ratio, test_ratio,
                  seed=42, output_dir=None):
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.0")

    lesions = metadata.drop_duplicates("lesion_id")[["lesion_id", "dx"]]

    train_lesions, temp_lesions = train_test_split(
        lesions,
        test_size=val_ratio + test_ratio,
        stratify=lesions["dx"],
        random_state=seed,
    )
    val_lesions, test_lesions = train_test_split(
        temp_lesions,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_lesions["dx"],
        random_state=seed,
    )

    train_df = metadata[metadata["lesion_id"].isin(train_lesions["lesion_id"])].copy()
    val_df = metadata[metadata["lesion_id"].isin(val_lesions["lesion_id"])].copy()
    test_df = metadata[metadata["lesion_id"].isin(test_lesions["lesion_id"])].copy()

    assert set(train_df["lesion_id"]).isdisjoint(val_df["lesion_id"])
    assert set(train_df["lesion_id"]).isdisjoint(test_df["lesion_id"])
    assert set(val_df["lesion_id"]).isdisjoint(test_df["lesion_id"])

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
        test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    return train_df, val_df, test_df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    metadata = load_metadata(os.path.join(base_dir, "HAM10000Dataset"))
    train_df, val_df, test_df = split_dataset(metadata, 0.7, 0.2, 0.1, output_dir=os.path.join(base_dir, "splits"))

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"{split_name}: {len(split_df)} images, {split_df['lesion_id'].nunique()} lesions")