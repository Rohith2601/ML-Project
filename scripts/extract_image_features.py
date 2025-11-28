# scripts/extract_image_features.py
#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."
IMG_DIR = os.path.join(ROOT, "images")
PREP = os.path.join(ROOT, "prepared")
os.makedirs(PREP, exist_ok=True)

# Load metadata to get image paths
df_train = pd.read_csv(os.path.join(ROOT, "train.csv"))
df_test  = pd.read_csv(os.path.join(ROOT, "test.csv"))

device = "cuda" if torch.cuda.is_available() else "cpu"

# EfficientNet-B0 feature extractor
model = models.efficientnet_b0(pretrained=True)
model.classifier = nn.Identity()  # remove final classification layer
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def extract_features(img_paths):
    features = []
    for img_file in tqdm(img_paths):
        path = os.path.join(IMG_DIR, img_file)
        try:
            img = Image.open(path).convert("RGB")
            x = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model(x).cpu().numpy().squeeze()
            features.append(feat)
        except:
            features.append(np.zeros(1280))  # EfficientNet-B0 feature dim
    return np.vstack(features)

# Train features
train_feats = extract_features(df_train["image_link"].values)
np.save(os.path.join(PREP, "X_img_train.npy"), train_feats)
print("Saved train image features:", train_feats.shape)

# Test features
test_feats = extract_features(df_test["image_link"].values)
np.save(os.path.join(PREP, "X_img_test.npy"), test_feats)
print("Saved test image features:", test_feats.shape)

