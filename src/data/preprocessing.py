import pandas as pd
import urllib.request
import os
from sklearn.model_selection import train_test_split


def load_sst2_dataset():
    """Download SST-2 dataset directly without pyarrow."""
    print("Downloading SST-2 dataset...")

    os.makedirs("data/raw", exist_ok=True)

    # Download train and validation splits directly
    base_url = "https://raw.githubusercontent.com/clairett/pytorch-sentiment-classification/master/data/SST2"

    files = {
        "train": "train.tsv",
        "val":   "dev.tsv"
    }

    all_texts, all_labels = [], []

    for split, filename in files.items():
        filepath = f"data/raw/{split}.tsv"
        if not os.path.exists(filepath):
            url = f"{base_url}/{filename}"
            print(f"Downloading {split} data...")
            urllib.request.urlretrieve(url, filepath)

        df = pd.read_csv(filepath, sep='\t', header=None, names=['text','label'])
        all_texts.append(df['text'].tolist())
        all_labels.append(df['label'].tolist())
        print(f"Loaded {len(df)} {split} samples")

    return all_texts[0], all_labels[0], all_texts[1], all_labels[1]


def save_to_csv(texts, labels, filepath):
    """Save texts and labels to CSV."""
    df = pd.DataFrame({'text': texts, 'label': labels})
    df.to_csv(filepath, index=False)
    print(f"Saved {len(df)} samples to {filepath}")


def load_from_csv(filepath):
    """Load texts and labels from CSV."""
    df = pd.read_csv(filepath)
    return df['text'].tolist(), df['label'].tolist()


def prepare_data():
    """Download SST-2 and save to data/processed/."""
    train_texts, train_labels, val_texts, val_labels = load_sst2_dataset()

    # Split val into val + test
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        val_texts, val_labels, test_size=0.5, random_state=42
    )

    os.makedirs("data/processed", exist_ok=True)
    save_to_csv(train_texts, train_labels, "data/processed/train.csv")
    save_to_csv(val_texts,   val_labels,   "data/processed/val.csv")
    save_to_csv(test_texts,  test_labels,  "data/processed/test.csv")

    print(f"\nData ready! Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")


if __name__ == "__main__":
    prepare_data()