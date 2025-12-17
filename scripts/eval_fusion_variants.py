import os
import sys
from typing import Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Make project root importable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models import TextModel, ImageModel, MultimodalModel, EarlyFusionModel, LateFusionModel, AttentionMultimodalModel  # noqa: E402

IMAGE_SHAPE = 224
TEXT_COL = 'text_emo'
IMAGE_COL = 'local_path'
LABEL_COL = 'label'
W2V_PATH = os.path.join(REPO_ROOT, 'data', 'models', 'WORD2VEC.model')
IMAGE_BASE = os.path.join(REPO_ROOT, 'data', 'processed')
MM_TEST_CSV = os.path.join(REPO_ROOT, 'data', 'processed', 'multimodal_test.csv')

class MMDataset(Dataset):
    def __init__(self, csv_path: str) -> None:
        self.df = pd.read_csv(csv_path)
        self.seq_len = 100
        self.w2v = Word2Vec.load(W2V_PATH)
        self.tfm = transforms.Compose([
            transforms.Resize((IMAGE_SHAPE, IMAGE_SHAPE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        text = str(row[TEXT_COL])
        rel = row[IMAGE_COL]
        label = int(row[LABEL_COL])

        tokens = [t for t in word_tokenize(text) if t in self.w2v.wv]
        ids = [self.w2v.wv.key_to_index[t] for t in tokens]
        seq = torch.tensor((ids + [0] * max(0, self.seq_len - len(ids)))[: self.seq_len], dtype=torch.long)

        img_path = os.path.join(IMAGE_BASE, rel)
        with Image.open(img_path) as im:
            im = im.convert('RGB')
            img_t = self.tfm(im)
        return seq, img_t, torch.tensor(label, dtype=torch.long)


def build_model(variant: str, device: torch.device) -> torch.nn.Module:
    num_classes = 3
    if variant == 'late_a05':
        text_cls = TextModel(num_classes, is_for_multimodal=False).to(device)
        img_cls = ImageModel(num_classes, IMAGE_SHAPE, is_for_multimodal=False).to(device)
        return LateFusionModel(text_cls, img_cls, num_classes, alpha=0.5).to(device)
    elif variant == 'early':
        text_m = TextModel(num_classes, is_for_multimodal=True).to(device)
        img_m = ImageModel(num_classes, IMAGE_SHAPE, is_for_multimodal=True).to(device)
        return EarlyFusionModel(text_m, img_m, num_classes).to(device)
    else:  # 'attention'
        text_m = TextModel(num_classes, is_for_multimodal=True).to(device)
        img_m = ImageModel(num_classes, IMAGE_SHAPE, is_for_multimodal=True).to(device)
        # Use attention-based model that matches checkpoints trained with attention
        return AttentionMultimodalModel(text_m, img_m, num_classes).to(device)


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float, list, list]:
    model.eval()
    correct = 0
    total = 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for seq, img, lbl in loader:
            seq = seq.to(device)
            img = img.to(device)
            lbl = lbl.to(device)
            out = model(seq, img)
            # out may be logits or probabilities; argmax works for both
            pred = out.argmax(dim=1)
            correct += (pred == lbl).sum().item()
            total += lbl.size(0)
            y_true.extend(lbl.cpu().tolist())
            y_pred.extend(pred.cpu().tolist())
    acc = correct / total if total > 0 else 0.0
    return 0.0, acc, y_pred, y_true


def run_variant(variant: str, ckpt_path: str):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if not os.path.exists(MM_TEST_CSV):
        raise SystemExit(f'Missing test CSV: {MM_TEST_CSV}')
    ds = MMDataset(MM_TEST_CSV)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model(variant, device)
    state = torch.load(ckpt_path, map_location=device)
    # tolerate minor naming diffs between versions
    model.load_state_dict(state, strict=False)

    _, acc, y_pred, y_true = evaluate(model, loader, device)
    print(f'[{variant.upper()}] Acc: {acc:.4f}')

    report = classification_report(y_true, y_pred, target_names=['negative','neutral','positive'], zero_division=0)
    print(f'\n[{variant.upper()}] classification_report:\n{report}\n')

    # Save confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    out_dir = os.path.join(REPO_ROOT, 'src', 'images')
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(6,5))
    plt.imshow(cm, cmap='Blues')
    plt.title(f'{variant.upper()} confusion matrix')
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha='center', va='center')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'fuse-{variant}-confusion-matrix.png'))
    plt.close()

if __name__ == '__main__':
    ckpts = [
        ('attention', os.path.join(REPO_ROOT, 'data', 'models', 'MULTI_attention.pt')),
        ('late_a05', os.path.join(REPO_ROOT, 'data', 'models', 'MULTI_late_a05.pt')),
        ('early',    os.path.join(REPO_ROOT, 'data', 'models', 'MULTI_early.pt')),
    ]
    for variant, path in ckpts:
        if not os.path.exists(path):
            print(f'[WARN] checkpoint missing: {path}, skip {variant}')
            continue
        run_variant(variant, path)
