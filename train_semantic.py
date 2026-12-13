
import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    DeepLabV3_ResNet50_Weights
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = "dataset"

DATA_ROOT = os.path.join(
    ROOT, "dataset", "semantic_drone_dataset"
)

IMAGE_DIR = os.path.join(DATA_ROOT, "original_images")
MASK_DIR = os.path.join(DATA_ROOT, "label_images_semantic")
CSV_PATH = os.path.join(ROOT, "class_dict_seg.csv")

OUTPUT_DIR = "semantic_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = 512
BATCH_SIZE = 1
EPOCHS = 5
LEARNING_RATE = 0.0001

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 55)
print("AERIAL SEMANTIC SEGMENTATION TRAINING")
print("=" * 55)

print("Device:", DEVICE)

# ImageNet normalization for pretrained ResNet50
MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)


# ==================================================
# 2. LOAD CLASS INFORMATION
# ==================================================

df = pd.read_csv(CSV_PATH)

CLASS_NAMES = df["name"].astype(str).tolist()

NUM_CLASSES = len(CLASS_NAMES)

print("\nNumber of classes:", NUM_CLASSES)

for class_id, class_name in enumerate(CLASS_NAMES):
    print(f"{class_id}: {class_name}")


# ==================================================
# 3. DATASET CLASS
# ==================================================

class SemanticDroneDataset(Dataset):

    def __init__(self, image_files):

        self.image_files = image_files

    def __len__(self):

        return len(self.image_files)

    def __getitem__(self, index):

        filename = self.image_files[index]

        image_path = os.path.join(
            IMAGE_DIR,
            filename + ".jpg"
        )

        mask_path = os.path.join(
            MASK_DIR,
            filename + ".png"
        )

        # Load original aerial image
        image = Image.open(
            image_path
        ).convert("RGB")

        # Load semantic ground-truth mask
        mask = Image.open(
            mask_path
        ).convert("L")

        # Resize image
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        # Nearest-neighbor preserves class IDs
        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST
        )

        image = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        mask = np.asarray(
            mask,
            dtype=np.int64
        )

        # Normalize image for pretrained ResNet50
        image = (image - MEAN) / STD

        # Convert image to tensor
        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        )

        # Convert mask to tensor
        mask = torch.from_numpy(
            mask.copy()
        )

        # Validate mask class IDs
        if mask.min() < 0 or mask.max() >= NUM_CLASSES:

            raise ValueError(
                f"Invalid class ID in mask: {filename}"
            )

        return image, mask


# ==================================================
# 4. DATASET SPLIT
# ==================================================

all_files = sorted([
    os.path.splitext(filename)[0]
    for filename in os.listdir(IMAGE_DIR)
    if filename.lower().endswith(".jpg")
])

# Keep only images with corresponding masks
all_files = [
    filename
    for filename in all_files
    if os.path.isfile(
        os.path.join(MASK_DIR, filename + ".png")
    )
]

random.shuffle(all_files)

if len(all_files) < 400:

    raise RuntimeError(
        f"Expected 400 paired images, found {len(all_files)}"
    )

# Fixed split: 320 / 40 / 40
train_files = all_files[:320]
val_files = all_files[320:360]
test_files = all_files[360:400]

print("\nDataset split:")
print("Training images:", len(train_files))
print("Validation images:", len(val_files))
print("Held-out test images:", len(test_files))

# Save exact split for reproducibility
with open(
    os.path.join(OUTPUT_DIR, "dataset_split.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write("TRAINING IMAGES\n")
    f.write("\n".join(train_files))

    f.write("\n\nVALIDATION IMAGES\n")
    f.write("\n".join(val_files))

    f.write("\n\nHELD-OUT TEST IMAGES\n")
    f.write("\n".join(test_files))


# ==================================================
# 5. DATA LOADERS
# ==================================================

train_dataset = SemanticDroneDataset(train_files)
val_dataset = SemanticDroneDataset(val_files)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==================================================
# 6. LOAD PRETRAINED DEEPLABV3 MODEL
# ==================================================

print("\nLoading pretrained DeepLabV3-ResNet50...")

model = deeplabv3_resnet50(
    weights=DeepLabV3_ResNet50_Weights.DEFAULT
)

# Replace classifier for 24 aerial semantic classes
model.classifier[4] = nn.Conv2d(
    in_channels=256,
    out_channels=NUM_CLASSES,
    kernel_size=1
)

model = model.to(DEVICE)

print("Model loaded successfully.")
print("Output classes:", NUM_CLASSES)


# ==================================================
# 7. LOSS AND OPTIMIZER
# ==================================================

# Class 0 = unlabeled, excluded from loss
criterion = nn.CrossEntropyLoss(
    ignore_index=0
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==================================================
# 8. FREEZE BATCH NORMALIZATION STATISTICS
# ==================================================

def freeze_batch_norm():

    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):

            module.eval()


# ==================================================
# 9. VALIDATION FUNCTION
# ==================================================

def evaluate(loader):

    model.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)["out"]

            loss = criterion(
                outputs,
                masks
            )

            total_loss += loss.item()
            batches += 1

    return total_loss / max(batches, 1)


# ==================================================
# 10. TRAINING LOOP
# ==================================================

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    # Prevent BatchNorm error with batch size 1
    freeze_batch_norm()

    running_loss = 0.0

    print("\n" + "=" * 55)

    print(
        f"EPOCH {epoch + 1}/{EPOCHS}"
    )

    print("=" * 55)

    for step, (images, masks) in enumerate(train_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)["out"]

        loss = criterion(
            outputs,
            masks
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if (step + 1) % 20 == 0:

            print(
                f"Step {step + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    train_loss = (
        running_loss / len(train_loader)
    )

    val_loss = evaluate(val_loader)

    print("\nEpoch Results:")

    print(
        f"Training Loss: {train_loss:.4f}"
    )

    print(
        f"Validation Loss: {val_loss:.4f}"
    )

    # Save best validation checkpoint
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        checkpoint_path = os.path.join(
            OUTPUT_DIR,
            "best_model.pth"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "num_classes": NUM_CLASSES,
                "image_size": IMAGE_SIZE,
                "mean": MEAN.flatten().tolist(),
                "std": STD.flatten().tolist()
            },
            checkpoint_path
        )

        print("\nBest model checkpoint saved!")


# ==================================================
# 11. SAVE FINAL TRAINING INFORMATION
# ==================================================

print("\n" + "=" * 55)

print("TRAINING FINISHED")

print("=" * 55)

print(
    "Best validation loss:",
    round(best_val_loss, 4)
)

print(
    "Model checkpoint:",
    os.path.join(OUTPUT_DIR, "best_model.pth")
)

print(
    "Dataset split:",
    os.path.join(OUTPUT_DIR, "dataset_split.txt")
)

print("\nNext stage: Held-out test evaluation.")
