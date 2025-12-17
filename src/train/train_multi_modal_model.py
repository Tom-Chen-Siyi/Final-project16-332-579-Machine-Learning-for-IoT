if __name__ == '__main__' and  __package__ is None:
    import sys
    from os import path
    sys.path.append( path.dirname( path.dirname( path.abspath(__file__) ) ) )

from sklearn.model_selection import train_test_split
from models import ImageModel, TextModel, MultimodalModel, ImageResNetModel, EarlyFusionModel, LateFusionModel, AttentionMultimodalModel
from dataset_generators import MultimodalDataset
import utils as ut
import numpy as np
from torch.utils.data import Subset, DataLoader
import os
import torch
import torch.nn as nn


MODEL_NAME = os.getenv("MODEL_NAME", "MULTIMODAL_MODEL")
IMAGE_SHAPE = 224
TEXT_COL = "text_emo"
LABEL_COL = "label"
IMAGE_COL = "local_path"
NUM_CLASSES = 3
BATCH_SIZE = int(os.getenv("MULTI_BATCH", "128"))
LR = float(os.getenv("LR", "0.001"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.0"))
OPTIMIZER = os.getenv("OPTIMIZER", "adamw").lower()
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
EPOCHS = int(os.getenv("MULTI_EPOCHS", "20"))
NUM_WORKERS = int(os.getenv("MULTI_WORKERS", "4"))



data = MultimodalDataset(IMAGE_SHAPE, TEXT_COL, IMAGE_COL, LABEL_COL)

indices = np.arange(len(data))
train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)

train_data = Subset(data, train_indices)
test_data = Subset(data, test_indices)


# create data loaders for train and test sets
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True, num_workers=NUM_WORKERS)



text_model = TextModel(NUM_CLASSES, True).to(DEVICE)
img_backbone = os.getenv("IMAGE_BACKBONE", "cnn")
if img_backbone == "resnet18":
    image_model = ImageResNetModel(NUM_CLASSES, is_for_multimodal=True, pretrained=os.getenv("IMAGE_PRETRAINED","0")=="1").to(DEVICE)
else:
    image_model = ImageModel(NUM_CLASSES, IMAGE_SHAPE, True).to(DEVICE)

fusion_type = os.getenv("FUSION_TYPE", "attention")
if fusion_type == "early":
    model = EarlyFusionModel(text_model, image_model, NUM_CLASSES).to(DEVICE)
elif fusion_type == "late":
    # create separate classifiers for late fusion (non-multimodal variants)
    text_cls = TextModel(NUM_CLASSES, is_for_multimodal=False).to(DEVICE)
    img_cls = ImageModel(NUM_CLASSES, IMAGE_SHAPE, is_for_multimodal=False).to(DEVICE) if img_backbone != "resnet18" else ImageResNetModel(NUM_CLASSES, is_for_multimodal=False, pretrained=os.getenv("IMAGE_PRETRAINED","0")=="1").to(DEVICE)
    alpha = float(os.getenv("FUSION_ALPHA", "0.5"))
    model = LateFusionModel(text_cls, img_cls, NUM_CLASSES, alpha=alpha).to(DEVICE)
else:
    # default/attention fusion
    model = AttentionMultimodalModel(text_model, image_model, NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()
if OPTIMIZER == "adamw":
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
else:
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
model


print()
print(" ############# MODEL SUMMARY ############# ")
print()
print(model)
print()
print(" ############ ############# ############ ")
print()

ut.train(model, train_loader, test_loader, EPOCHS, MODEL_NAME, optimizer, criterion, DEVICE, True)



