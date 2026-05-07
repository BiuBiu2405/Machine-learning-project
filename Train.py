import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
import os
from PIL import Image
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

DATA_PATH = '/kaggle/input/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized'
OUTPUT_PATH = '/kaggle/working'
csv_path = '/kaggle/input/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized/Data_Entry_2017.csv'
images_dir = '/kaggle/input/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized/images-224/images-224'
BATCH_SIZE = 32
NUM_EPOCHS = 2
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 14
VALIDATION_SPLIT = 0.2
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


class DenseNet121(nn.Module):
    def __init__(self, out_size):
        super(DenseNet121, self).__init__()
        self.densenet121 = torchvision.models.densenet121(pretrained=True)
        num_ftrs = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(num_ftrs, out_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.densenet121(x)
        return x


class ChestXRayDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform
        # Các label trong dataset
        self.labels = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
                       'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
                       'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
                       'Pleural_Thickening', 'Hernia']

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image_name = row['Image Index']
        image_path = os.path.join(self.image_dir, image_name)

        try:
            image = Image.open(image_path).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)

        labels = torch.zeros(len(self.labels), dtype=torch.float32)
        finding = row['Finding Labels']

        if pd.notna(finding) and finding != 'No Finding':
            findings = finding.split('|')
            for i, label in enumerate(self.labels):
                if label in findings:
                    labels[i] = 1.0

        return image, labels


train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.TenCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def load_data():
    print("Loading data...")

    df = pd.read_csv(csv_path)
    print(f"Total images: {len(df)}")

    existing_images = []
    for idx, row in df.iterrows():
        image_path = os.path.join(images_dir, row['Image Index'])
        if os.path.exists(image_path):
            existing_images.append(idx)

    df = df.loc[existing_images].reset_index(drop=True)
    print(f"Images found: {len(df)}")

    val_size = int(len(df) * VALIDATION_SPLIT)
    train_size = len(df) - val_size

    train_df = df[:train_size]
    val_df = df[train_size:]

    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")

    train_dataset = ChestXRayDataset(train_df, images_dir, transform=train_transform)
    val_dataset = ChestXRayDataset(val_df, images_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(train_loader, desc="Training")
    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(train_loader)
    return avg_loss


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validating")
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            all_preds.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

            progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(val_loader)

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    preds_binary = (all_preds >= 0.5).astype(int)
    accuracy = np.mean(preds_binary == all_labels)

    return avg_loss, accuracy


def main():
    print(f"Device: {DEVICE}")

    train_loader, val_loader = load_data()

    model = DenseNet121(out_size=NUM_CLASSES).to(DEVICE)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                     patience=2)

    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print(f"{'=' * 50}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            # Save best model
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_accuracy': val_acc,
            }
            checkpoint_path = os.path.join(OUTPUT_PATH, 'model.pth.tar')
            torch.save(checkpoint, checkpoint_path)
            print(f"Model saved to {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping after {patience} epochs without improvement")
                break

    print("\nTraining completed!")
    print(f"Best model saved to {os.path.join(OUTPUT_PATH, 'model.pth.tar')}")


if __name__ == '__main__':
    main()