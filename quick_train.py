"""
Quick training script (no MLflow) for model capability measurement.
Usage: python quick_train.py [--model standard|lightweight] [--epochs 50]
"""
import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from models.cnn_model import get_model
from utils.dataset import OnlineMelDataset
import torch, torch.nn as nn
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="standard", choices=["standard", "lightweight"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Model: {args.model} | Epochs: {args.epochs}")

    train_ds = OnlineMelDataset(split="train")
    val_ds = OnlineMelDataset(split="val")
    test_ds = OnlineMelDataset(split="test")
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    model = get_model(args.model, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0

    print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Time'}")
    print("=" * 65)

    for epoch in range(args.epochs):
        t0 = time.time()

        # Train
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        train_loss /= total
        train_acc = correct / total

        # Val
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += loss_fn(outputs, labels).item() * images.size(0)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)
        val_loss /= total
        val_acc = correct / total

        scheduler.step(val_loss)

        # Early stopping
        if val_acc > best_val_acc + 1e-4:
            best_val_acc = val_acc
            patience_counter = 0
            best_epoch = epoch + 1
            os.makedirs(CHECKPOINT_DIR, exist_ok=True)
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"best_model_{args.model}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": {
                    "model": args.model,
                    "num_classes": NUM_CLASSES,
                    "genres": GENRES,
                    "n_mels": N_MELS,
                    "spec_size": (SPEC_HEIGHT, SPEC_WIDTH),
                    "embedding_dim": EMBEDDING_DIM,
                },
            }, ckpt_path)
        else:
            patience_counter += 1

        elapsed = time.time() - t0
        marker = " *" if patience_counter == 0 else ""
        print(f"{epoch+1:<8} {train_loss:<12.4f} {train_acc:<12.4f} "
              f"{val_loss:<12.4f} {val_acc:<12.4f} {elapsed:.0f}s{marker}")

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print(f"\nBest val_acc: {best_val_acc:.4f} at epoch {best_epoch}")

    # Test evaluation
    print("\n--- Test Evaluation ---")
    checkpoint = torch.load(
        os.path.join(CHECKPOINT_DIR, f"best_model_{args.model}.pt"),
        map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    test_correct, test_total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    test_acc = test_correct / test_total
    from sklearn.metrics import classification_report
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"\n{classification_report(all_labels, all_preds, target_names=GENRES, zero_division=0)}")

    return test_acc


if __name__ == "__main__":
    main()
