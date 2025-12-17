import torch
from torch import nn
import os
import pandas as pd
from gensim.models import Word2Vec

dir = os.path.dirname(__file__)
word2vec_path = os.path.join(dir, '..', '..', 'data', 'models', 'WORD2VEC.model')

class TextModel(nn.Module):
    def __init__(self, NUM_CLASSES, is_for_multimodal=False):
        super(TextModel, self).__init__()

        w2v = Word2Vec.load(word2vec_path)
        EMBEDDING_MATRIX = w2v.wv.vectors

        self.is_for_multimodal = is_for_multimodal
        self.HIDDEN_SIZE = 50
        vocab_size, embedding_dim = EMBEDDING_MATRIX.shape
        # Ablations via env vars
        random_init = os.getenv('TEXT_RANDOM_EMBED', '0') == '1'
        freeze_embed = os.getenv('TEXT_FREEZE_EMBED', '1') == '1'
        remove_lstm = os.getenv('TEXT_REMOVE_LSTM', '0') == '1'
        self.remove_lstm = remove_lstm

        if random_init:
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
        else:
            self.embedding = nn.Embedding.from_pretrained(torch.tensor(EMBEDDING_MATRIX), freeze=freeze_embed)
        self.dropout = nn.Dropout(0.5)
        if not self.remove_lstm:
            self.lstm1 = nn.LSTM(embedding_dim, self.HIDDEN_SIZE, batch_first=True, bidirectional=True)
            feature_dim = self.HIDDEN_SIZE * 2
        else:
            self.lstm1 = None
            feature_dim = embedding_dim
        if not self.is_for_multimodal:
            self.fc = nn.Linear(feature_dim, NUM_CLASSES)

    def forward(self, x):
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)
        if not self.remove_lstm:
            output1, _ = self.lstm1(embedded)
            last_hidden_state = torch.cat((output1[:, -1, :self.HIDDEN_SIZE], output1[:, 0, self.HIDDEN_SIZE:]), dim=1)
            features = last_hidden_state
        else:
            # Mean pooling over sequence length
            features = embedded.mean(dim=1)
        if self.is_for_multimodal:
            return features
        logits = self.fc(features)  # logits for CrossEntropyLoss
        return logits