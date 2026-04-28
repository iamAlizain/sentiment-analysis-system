import os
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.data.preprocessing import prepare_data, load_from_csv
from src.data.dataset import SentimentDataset
from src.models.sentiment_model import SentimentModel
from src.models.trainer import train_epoch, evaluate


def load_config(path="config.yaml"):
    return {
        'model': {
            'name': 'distilbert-base-uncased',
            'num_labels': 2,
            'max_length': 128
        },
        'training': {
            'epochs': 3,
            'batch_size': 16,
            'learning_rate': 2e-5,
            'warmup_ratio': 0.1,
            'weight_decay': 0.01,
            'grad_clip': 1.0,
            'early_stopping_patience': 2
        },
        'data': {
            'train_path': 'data/processed/train.csv',
            'val_path': 'data/processed/val.csv',
            'test_path': 'data/processed/test.csv'
        },
        'paths': {
            'checkpoint_dir': 'models/checkpoints'
        }
    }


def main():
    # Load config
    config = load_config()
    print("Config loaded successfully!")

    # Settings
    MODEL_NAME  = config['model']['name']
    NUM_LABELS  = config['model']['num_labels']
    MAX_LENGTH  = config['model']['max_length']
    EPOCHS      = config['training']['epochs']
    BATCH_SIZE  = config['training']['batch_size']
    LR          = config['training']['learning_rate']
    WARMUP      = config['training']['warmup_ratio']
    PATIENCE    = config['training']['early_stopping_patience']
    CKPT_DIR    = config['paths']['checkpoint_dir']

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Step 1 — Prepare data (download SST-2)
    if not os.path.exists("data/processed/train.csv"):
        print("\nPreparing data...")
        prepare_data()
    else:
        print("\nData already prepared, skipping download.")

    # Step 2 — Load CSVs
    train_texts, train_labels = load_from_csv("data/processed/train.csv")
    val_texts,   val_labels   = load_from_csv("data/processed/val.csv")
    test_texts,  test_labels  = load_from_csv("data/processed/test.csv")

    print(f"Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")

    # Step 3 — Tokenizer
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Step 4 — Datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset   = SentimentDataset(val_texts,   val_labels,   tokenizer, MAX_LENGTH)
    test_dataset  = SentimentDataset(test_texts,  test_labels,  tokenizer, MAX_LENGTH)

    # Step 5 — DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Step 6 — Model
    sentiment_model = SentimentModel(MODEL_NAME, NUM_LABELS)
    model           = sentiment_model.load_model()

    # Step 7 — Optimizer & Scheduler
    optimizer     = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps   = len(train_loader) * EPOCHS
    warmup_steps  = int(total_steps * WARMUP)
    scheduler     = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    scaler = GradScaler()

    # Step 8 — Training loop
    print("\n" + "="*50)
    print("Starting Training")
    print("="*50)

    best_f1         = 0
    patience_counter = 0
    train_losses    = []
    val_losses      = []

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 30)

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, scaler
        )
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f}   | Val Acc:   {val_acc:.4f} | Val F1: {val_f1:.4f}")

        # Save best model
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            os.makedirs(CKPT_DIR + "/best", exist_ok=True)
            model.save_pretrained(CKPT_DIR + "/best")
            tokenizer.save_pretrained(CKPT_DIR + "/best")
            print(f"  ✓ Best model saved! (F1={best_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print("Early stopping triggered!")
                break

    # Step 9 — Final test evaluation
    print("\n" + "="*50)
    print("Final Evaluation on Test Set")
    print("="*50)
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Test F1: {test_f1:.4f}")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()