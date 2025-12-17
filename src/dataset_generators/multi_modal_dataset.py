import pandas as pd
from torch.utils import data as torch_data
import torchvision.transforms as transforms
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import os
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
import torch
from tqdm import tqdm
import random

# Determine dataset file paths
_dir = os.path.dirname(__file__)
_default_csv = os.path.join(_dir, '..', '..', 'data', 'processed', 'multimodal.csv')
_csv_override = os.environ.get('MULTI_CSV_PATH')
CSV_PATH = _csv_override if _csv_override else _default_csv
_repo_root = os.path.abspath(os.path.join(_dir, '..', '..'))
IMAGE_BASE = os.environ.get('MULTI_IMAGE_BASE', os.path.join(_repo_root, 'data', 'processed'))
W2V_PATH = os.path.join(_dir, '..', '..', 'data', 'models', 'WORD2VEC.model')

class MultimodalDataset(torch_data.Dataset):
    def __init__(self, IMAGE_SHAPE: int, TEXT_COL: str, IMAGE_COL: str, LABEL_COL: str) -> None:
        super().__init__()
        self.transform = transforms.Compose([
                        transforms.Resize((IMAGE_SHAPE, IMAGE_SHAPE)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
        self.IMG_SHAPE = IMAGE_SHAPE
        self.IMAGE_COL = IMAGE_COL
        self.LABEL_COL = LABEL_COL
        self.TEXT_COL = TEXT_COL

        self.dataframe = pd.read_csv(CSV_PATH)
        limit_env = os.getenv('MULTI_LIMIT')
        if limit_env:
            try:
                lim = int(limit_env)
                if lim > 0:
                    self.dataframe = self.dataframe.copy().head(lim)
            except Exception:
                pass
        self.w2v = Word2Vec.load(W2V_PATH)
        self.SEQUENCE_LENGTH = 100
        self._seqs = self._build_seqs()
        
    def _build(self):
        pass  # placeholder to satisfy linter; actual method defined below

    def _build_seqs(self):
        seqs = []
        for idx in range(len(self.dataframe)):
            text = str(self.dataframe.loc[idx, self.TEXT_COL])
            tokens = word_tokenize(text)
            ids = [self.w2v.wv.key_to_index[t] for t in tokens if t in self.w2v.wv]
            tensor = torch.tensor(ids + [0] * (self.SEQUENCE_LENGTH - len(ids)))[: self.SEQUENCE_LENGTH]
            seqs.append(tensor)
        return seqs

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int):
        rel = self.dataframe.loc[idx, self.IMAGE_COL]
        label = self.dataframe.loc[idx, self.LABEL_COL]
        img_path = os.path.join(IMAGE_BASE, rel)
        img = Image.open(img_path).convert('RGB')
        img_t = self.transform(img)
        seq = self._seqs[idx]
        drop_text_p = float(os.getenv('MULTI_DROP_TEXT', '0.0'))
        drop_image_p = float(os.getenv('MULTI_DROP_IMAGE', '0.0'))
        if random.random() < drop_text_p:
            seq = torch.zeros_like(seq)
        if random.random() < drop_image_p:
            img_t = torch.zeros_like(img_t)
        return seq, img_t, label
