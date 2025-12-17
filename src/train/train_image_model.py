if __name__ == '__main__' and  __package__ is None:
    import sys
    from os import path
    sys.path.append( path.dirname( path.dirname( path.abspath(__file__) ) ) )

from sklearn.model_selection import train_test_split
from models import ImageModel
from dataset_generators import ImageDataset
import utils as ut
import os
import numpy as np
from torch.utils.data import Subset, DataLoader
from torchviz import make_dot
import torch
import torch.nn as nn
from models import ImageResNetModel
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


MODEL_NAME = os.getenv("MODEL_NAME", "IMAGES_MODEL")
IMAGE_SHAPE = 224
IMAGE_COL = "local_path"
LABEL_COL = "label"
LR = float(os.getenv("IMG_LR", "0.001"))
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = int(os.getenv("IMG_BATCH", "228"))
EPOCHS = int(os.getenv("IMG_EPOCHS", "20"))
NUM_CLASSES = 3

root = os.path.join(os.path.dirname(__file__), '..', '..')
processed = os.path.join(root, 'data', 'processed')
train_csv = os.path.join(processed, 'train_images.csv')
val_csv = os.path.join(processed, 'val_images.csv')
test_csv = os.path.join(processed, 'test_images.csv')

def ensure_official_image_splits():
    # Build train/val/test_images.csv from official B-T4SA splits if files exist
    needed = [train_csv, val_csv, test_csv]
    if all(os.path.exists(p) for p in needed):
        return
    split_files = {
        'train': os.path.join(processed, 'b-t4sa_train.txt'),
        'val':   os.path.join(processed, 'b-t4sa_val.txt'),
        'test':  os.path.join(processed, 'b-t4sa_test.txt'),
    }
    if not all(os.path.exists(v) for v in split_files.values()):
        return
    import pandas as pd
    def to_csv(txt_path, out_csv):
        rows = []
        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p, lab = line.rsplit(' ', 1)
                rows.append((p, int(lab)))
        pd.DataFrame(rows, columns=['local_path','label']).to_csv(out_csv, index=False)
    to_csv(split_files['train'], train_csv)
    to_csv(split_files['val'], val_csv)
    to_csv(split_files['test'], test_csv)

ensure_official_image_splits()

if all(os.path.exists(p) for p in [train_csv, val_csv, test_csv]):
    train_data = ImageDataset(IMAGE_SHAPE, IMAGE_COL, LABEL_COL, csv_path=train_csv)
    test_data = ImageDataset(IMAGE_SHAPE, IMAGE_COL, LABEL_COL, csv_path=val_csv)
    holdout_data = ImageDataset(IMAGE_SHAPE, IMAGE_COL, LABEL_COL, csv_path=test_csv)
else:
    data = ImageDataset(IMAGE_SHAPE, IMAGE_COL, LABEL_COL)
    indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)
    train_data = Subset(data, train_indices)
    test_data = Subset(data, test_indices)
    holdout_data = None

NUM_WORKERS = int(os.getenv("IMG_WORKERS", "4"))
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True, num_workers=NUM_WORKERS)
holdout_loader = DataLoader(holdout_data, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True, num_workers=NUM_WORKERS) if holdout_data is not None else None

backbone = os.getenv("IMAGE_BACKBONE", "cnn")
if backbone == "resnet18":
    model = ImageResNetModel(NUM_CLASSES, is_for_multimodal=False, pretrained=os.getenv("IMAGE_PRETRAINED","0")=="1").to(DEVICE)
else:
    model = ImageModel(NUM_CLASSES, IMAGE_SHAPE).to(DEVICE)

criterion = nn.CrossEntropyLoss()
opt = os.getenv("IMG_OPT", "adam")
if opt.lower() == "sgd":
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)


print()
print(" ############# MODEL SUMMARY ############# ")
print()
print(model)
print()
print(" ############ ############# ############ ")
print()

# Train and persist metrics CSV
_ = ut.train(model, train_loader, test_loader, EPOCHS, MODEL_NAME, optimizer, criterion, DEVICE, False)

# Plot and save accuracy curves from metrics CSV if available
images_dir = os.path.join(root, 'src', 'images')
os.makedirs(images_dir, exist_ok=True)
metrics_path = os.path.join(root, 'metrics', f'{MODEL_NAME}.csv')
try:
    import pandas as pd  # ensure available
    df_hist = pd.read_csv(metrics_path)
    if {'epoch','train_acc','val_acc'}.issubset(set(df_hist.columns)):
        plt.figure(figsize=(7,4))
        plt.plot(df_hist['epoch'], df_hist['train_acc'], label='Train Acc')
        plt.plot(df_hist['epoch'], df_hist['line'] if False else df_hist['val_acc'], label='Val Acc')
        plt.xlabel('Epoch'); 
        plt.ylabel('Accuracy'); 
        plt.title(f'{MODEL_NAME} Accuracy')
        plt.legend(); 
        plt.tight_layout()
        plt.savefig(os.path.join(images_dir, f'{MODEL_NAME.lower()}-accuracy-graph.png'))
        plt.close()
except Exception as e:
    print('Skipping accuracy graph:', e)

# Evaluate on holdout (test) if available; otherwise evaluate on validation split
eval_loader = holdout_loader if holdout_loader is not None else test_loader
split_name = 'test' if holdout_loader is not None else 'val'

test_loss, test_acc, y_pred, y_true = ut.test(model, eval_loader, criterion, DEVICE, False)
print(f"{split_name.upper()} --> Loss: {test_loss:.4f}, Acc: {test_acc:.4f}")

# Create and save classification report and confusion matrix
try:
    target_names = ['negative','neutral','positive']
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4, zero_division=0)
    metrics_dir = os.path.join(root, 'metrics'); os.makedirs(metrics_dir, exist_ok=True)
    with open(os.path.join(metrics_dir, f'{MODEL_NAME}_{split_name}_report.txt'), 'w') as f:
        f.write(f'{split_name.upper()} Loss: {test_loss:.4f}, Acc: {test_acc:.4f}\n')
        f.write(report)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title(f'{MODEL_NAME} {split_name} Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, f'{MODEL_NAME.lower()}-{split_name}-confusion-matrix.png'))
    plt.close()
except Exception as e:
    print('Skipping confusion matrix/report:', e)

# text, _ = next(iter(train_loader))
# output = model(text.to(DEVICE))

# archi = make_dot(output, params=dict(model.named_parameters()))

# archi.save("images_model_archi", "C:/Users/MourtadaHouari/Desktop/sentiment-analysis/src/images")
# archi.render('C:/Users/MourtadaHouari/Desktop/sentiment-analysis/src/images/images_model_archi', format='png')
