if __name__ == '__main__' and  __package__ is None:
    import sys
    from os import path
    sys.path.append( path.dirname( path.dirname( path.abspath(__file__) ) ) )

from dataset_generators import TextDataset
from models import TextModel
import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
import utils as ut
import numpy as np
import os
import re
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Data set

MODEL_NAME = "RETRAINED_TEXT_MODEL"
TEXT_COL = "text_emo"
LABEL_COL = "label"
NUM_CLASSES = 3

BATCH_SIZE = 1024
LR = 0.001
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 2048
EPOCHS = 20

root = os.path.join(os.path.dirname(__file__), '..', '..')
processed = os.path.join(root, 'data', 'processed')
text_train_csv = os.path.join(processed, 'text_train.csv')
text_val_csv = os.path.join(processed, 'text_val.csv')
text_test_csv = os.path.join(processed, 'text_test.csv')

def ensure_official_text_splits():
    # Build text_{train,val,test}.csv from B-T4SA official splits if missing
    needed = [text_train_csv, text_val_csv, text_test_csv]
    if all(os.path.exists(p) for p in needed):
        return
    # Inputs
    raw_path = os.path.join(processed, 'raw_tweets_text.csv')
    tsv_path = os.path.join(root, 'data', 'raw', 't4sa_text_sentiment.tsv')
    split_files = {
        'train': os.path.join(processed, 'b-t4sa_train.txt'),
        'val':   os.path.join(processed, 'b-t4sa_val.txt'),
        'test':  os.path.join(processed, 'b-t4sa_test.txt'),
    }
    if not (os.path.exists(raw_path) and os.path.exists(tsv_path) and all(os.path.exists(v) for v in split_files.values())):
        return  # fall back to random split
    # Build TWID->label from tsv (argmax NEG/NEU/POS)
    tsv = pd.read_csv(tsv_path, sep='\t')
    if not set(['TWID','NEG','NEU','POS']).issubset(tsv.columns):
        return
    tsv['label'] = tsv[['NEG','NEU','POS']].values.argmax(axis=1)
    lab_map = tsv[['TWID','label']].copy()
    lab_map['TWID'] = lab_map['TWID'].astype(str)
    # Build TWID->text from raw
    raw = pd.read_csv(raw_path)
    id_col = 'id' if 'id' in raw.columns else next((c for c in ['tweet_id','TWID','tid','TweetID'] if c in raw.columns), None)
    txt_col = 'text' if 'text' in raw.columns else next((c for c in ['tweet','content','full_text'] if c in raw.columns), None)
    if id_col is None or txt_col is None:
        return
    text_map = raw[[id_col, txt_col]].rename(columns={id_col:'TWID', txt_col:'text_emo'})
    text_map['TWID'] = text_map['TWID'].astype(str)
    # Helper: from split txt build csv
    def build_csv(split_name, out_path):
        rows = []
        with open(split_files[split_name], 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p, lab = line.rsplit(' ', 1)
                m = re.search(r'/(\d+)-', p)
                if not m:
                    continue
                rows.append(m.group(1))
        df_ids = pd.DataFrame({'TWID': rows})
        merged = df_ids.merge(text_map, on='TWID', how='left').merge(lab_map, on='TWID', how='left')
        merged = merged.dropna(subset=['text_emo','label'])[['text_emo','label']]
        merged.to_csv(out_path, index=False)
    build_csv('train', text_train_csv)
    build_csv('val', text_val_csv)
    build_csv('test', text_test_csv)

ensure_official_text_splits()

if all(os.path.exists(p) for p in [text_train_csv, text_val_csv, text_test_csv]):
    train_data = TextDataset(TEXT_COL, LABEL_COL, csv_path=text_train_csv)
    test_data = TextDataset(TEXT_COL, LABEL_COL, csv_path=text_val_csv)
    holdout_data = TextDataset(TEXT_COL, LABEL_COL, csv_path=text_test_csv)
else:
    # fallback: old random split from a single text.csv
    data = TextDataset(TEXT_COL, LABEL_COL)
    indices = np.arange(len(data))
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)
    train_data = Subset(data, train_indices)
    test_data = Subset(data, test_indices)
    holdout_data = None

# loader
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
holdout_loader = DataLoader(holdout_data, batch_size=BATCH_SIZE, shuffle=False) if holdout_data is not None else None


# model
model = TextModel(NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
model



print()
print(" ############# MODEL SUMMARY ############# ")
print()
print(model)
print()
print(" ############ ############# ############ ")
print()

# train and persist learning curves CSV
hist = ut.train(model, train_loader, test_loader, EPOCHS, MODEL_NAME, optimizer, criterion, DEVICE, False)

# plot and save accuracy curves if CSV exists
images_dir = os.path.join(root, 'src', 'images'); os.makedirs(images_dir, exist_ok=True)
metrics_path = os.path.join(root, 'metrics', f'{MODEL_NAME}.csv')
try:
    df_hist = pd.read_csv(metrics_path)
    plt.figure(figsize= (7,4))
    plt.plot(df_hist['epoch'], df_hist['train_acc'], label='Train Acc')
    plt.plot(df_hist['epoch'], df_hist['val_acc'], label='Val Acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title(f'{MODEL_NAME} Accuracy')
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(images_dir, f'{MODEL_NAME.lower()}-accuracy-graph.png'))
    plt.close()
except Exception as e:
    print('Skip plotting accuracy graph:', e)

# evaluate on holdout (test) if available, else on validation set
eval_loader = holdout_loader if holdout_loader is not None else test_loader
split_name = 'test' if holdout_loader is not None else 'val'
test_loss, test_acc, y_pred, y_true = ut.test(model, eval_loader, criterion, DEVICE, False)
print(f"{split_name.upper()} --> Loss: {test_loss:.4f}, Acc: {test_acc:.4f}")

# classification report (print + save)
try:
    target_names = ['negative','neutral','positive']
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4, zero_division=0)
    os.makedirs(os.path.join(root, 'metrics'), exist_ok=True)
    with open(os.path.join(root, 'metrics', f'{MODEL_NAME}_{split_name}_report.txt'), 'w') as f:
        f.write(f'{split_name.upper()} Loss: {test_loss:.4f}, Acc: {test_acc:.4f}\\n')
        f.write(report)
    # confusion matrix image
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
