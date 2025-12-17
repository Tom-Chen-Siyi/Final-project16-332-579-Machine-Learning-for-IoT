import os
import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np
from torchvision import transforms
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from models import TextModel, ImageModel, MultimodalModel
import src.utils as ut

# Constants matching training setup
IMAGE_SHAPE = 224
TEXT_COL = 'text_emo'
IMAGE_COL = 'local_path'
LABEL_COL = 'label'
W2V_PATH = os.path.join('data', 'models', 'WORD2VEC.mpdel')  # fix below
IMAGE_BASE = os.path.join('data', 'processed')

class MultiModalEvalDataset(Dataset):
    def __init__(self, csv_path: str, image_base: str, image_size: int, w2v_path: str, drop_text: bool=False, drop_image: bool=False):
        self.df = pd.read_csv(csv_path)
        self.image_base = image_base
        self.image_size = image_size
        self.drop_text = drop_text
        self.drop_image = drop_image
        self.w2v = Word2Vec.load(w2v_path)
        self.seq_len = 100
        self.tfm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row[TEXT_COL])
        img_rel = row[IMAGE_COL]
        label = int(row[LABEL_COL])
        # text -> indices tensor length self.seq_len
        tokens = [t for t in word_tokenize(text) if t in self.w2v.wv]
        idxs = [self.w2v.wv.key_to_index[t] for t in tokens]
        seq = torch.tensor((idxs + [0]*self._pad_needed(len(idxs)))[:self.seq_len], dtype=torch.long)
        # image tensor
        img_path = os.path.join(self.image_base, img_rel)
        img = Image.open(img_path).convert('RGB')
        img_t = self.tfm(img)
        if self.drop_text:
            seq = torch.zeros_like(seq)
        if self.drop_image:
            img_t = torch.zeros_like(img_t)
        return seq, img_t, torch.tensor(label, dtype=torch.long)

    def _pad_needed(self, length:int)->int:
        need = self.seq_len - length
        return need if need>0 else 0


def prepare_multimodal_test_csv(root: str) -> str:
    mm_path = os.path.join(root, 'data', 'processed', 'multimodal.csv')
    test_list_path = os.path.join(root, 'data', 'processed', 'b-t4sa_test.txt')
    out_path = os.path.join(root, 'data', 'processed', 'multimodal_test.csv')
    if os.path.exists(test_list_path):
        df = pd.read_csv(mm_path)
        with open(test_list_path, 'r') as f:
            keep = [ln.strip() for ln in f if ln.strip()]
        df2 = df[df[IMAGE_COL].isin(keep)].reset_index(drop=True)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df2.to_csv(out_path, index=False)
        return out_path
    else:
        return mm_path


def load_model(device: torch.device) -> MultimodalModel:
    # Build sub-models in multimodal mode
    text_m = TextModel(NUM_CLASSES := 3, True).to(device)
    img_m = ImageModel(NUM_CLASSES, IMAGE_SHAPE, True).to(device)
    model = MultimodalModel(text_m, img_m, NUM_CLASSES).to(device)
    # Load trained weights
    ckpt = os.path.join('data', 'models', 'MULTIMODAL_MODEL.pt')
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    return model


def evaluate_model(model: MultimodalModel, dataloader: DataLoader, device: torch.device, mode: str):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for seq, img, labels in dataloader:
            seq, img, labels = seq.to(device), img.to(device), labels.to(device)
            if mode == 'both':
                outputs = model(seq, img)
            elif mode == 'text_only':
                outputs = model(seq, torch.zeros_like(img))
            elif mode == 'image_only':
                outputs = model(torch.zeros_like(seq), img)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(f"\n{mode} Evaluation:")
    print(classification_report(all_labels, all_preds))
    print(f"Overall Accuracy: {np.mean(np.array(all_labels) == np.array(all_preds)):.4f}")

    # Plot confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(3), yticklabels=range(3))
    plt.title(f'Confusion Matrix for {mode}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(os.path.join('src', 'images', f'confusion_matrix_{mode}.png'))
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate multimodal model on test dataset')
    parser.add_argument('--root', type=str, required=True, help='Root directory of the project')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for evaluation')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Prepare test dataset
    test_csv_path = prepare_multimodal_test_csv(args.root)
    eval_dataset = MultiModalEvalDataset(test_csv_path, IMAGE_BASE, IMAGE_SHAPE, W2V_PATH)
    eval_dataloader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)

    # Load model
    model = load_model(device)
    model.to(device)

    # Evaluate in three modes
    evaluate_model(model, eval_dataloader, device, 'both')
    evaluate_model(model, eval_dataloader, device, 'text_only')
    evaluate_model(model, eval_dataloader, device, 'image_only')


if __name__ == '__main__':
    main()
