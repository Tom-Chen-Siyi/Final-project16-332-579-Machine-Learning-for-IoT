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

# Make project root importable (so we can `from src.models import ...`)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models import TextModel, ImageModel, MultimodalModel  # noqa: E402
import src.utils as ut  # noqa: E402

IMAGE_SHAPE = 224
TEXT_COL = 'text_emo'
IMAGE_COL = 'local_path'
LABEL_COL = 'label'
W2V_PATH = os.path.join(REPO_ROOT, 'data', 'models', 'WORD2VEC.model')
IMAGE_BASE = os.path.join(REPO_ROOT, 'data', 'processed')
MM_TEST_CSV = os.path.join(REPO_ROOT, 'data', 'processed', 'multimodal_test.csv')

class MMDataset(Dataset):
    def __init__(self, csv_path: str, drop_text: bool = False, drop_image: bool = False) -> None:
        self.df = pd.read_csv(csv_path)
        self.drop_text = drop_text
        self.drop_image = drop_image
        self.seq_len = 100
        self.w2v = Word2Vec.load(W2V_PATH)
        self.tfm = transforms.Compose([
            transforms.Resize((IMAGE_SHAPE, IMAGE_SHAPE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.224, 0.225, 0.229]),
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
            img_t = transforms.functional.resize(im, (IMAGE_SHAPE, IMAGE_SHAPE))
            img_t = transforms.ToTensor()(img_t)
            img_t = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.224, 0.224, 0.225])(img_t)

        if self.drop_text:
            seq = torch.zeros_like(seq)
        if self.drop_image:
            img_t = torch.zeros_like(img_t)

        return seq, img_t, torch.tensor(label, dtype=torch.long)


def load_trained_multimodal(device: torch.device) -> MultimodalModel:
    num_classes = 3
    text_m = TextModel(num_classes, True).to(device)
    img_m = ImageModel(num_classes, IMAGE_SHAPE, True).to(device)
    model = MultimodalModel(text_m, img_m, num_classes).to(device)
    ckpt = os.path.join(REPO_DIR := REPO_ROOT, 'data', 'models', 'MULTIMODAL_MODEL.pt')
    state = torch.load(ck1 := ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate(mode: str) -> Tuple[float, float]:
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if not os.path.exists(MM_TEST_CSV):
        raise RuntimeError(f'Missing test CSV: {MM_TEST_CSV}')
    drop_text = (mode == 'text-only')
    drop_image = (mode == 'image-only')

    ds = MMDataset(MM_TEST_CSV, drop_text=drop_text, drop_image=drop_image)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    model = load_trained_multimodal(device)
    criterion = torch.nn.CrossEntropyLoss()

    avg_loss, avg_acc, y_pred, y_true = ut.test(model, loader, criterion, device, True)

    print(f'[{mode.upper()}] Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}')
    report = classification_report(y_true, y_pred, target_names=['negative', 'neutral', 'positive'], zero_division=0)
    print(f'\n[{mode.upper()}] classification_report:\n{report}\n')

    # Save confusion matrix image
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    out_dir = os.path.join(REPO_ROOT, 'src', 'images')
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap='Blues')
    plt.title(f'{mode.upper()} confusion matrix')
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha='center', va='center')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'mm-{mode}-confusion-matrix.png'))
    plt.close()

    return avg_loss, avg_acc

if __name__ == '__main__':
    for m in ['both', 'text-only', 'image-only']:
        evaluate(m)
