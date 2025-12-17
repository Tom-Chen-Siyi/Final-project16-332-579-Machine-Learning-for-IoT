import pandas as pd
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import os

dir = os.path.dirname(__file__)
csv_file_path = os.path.join(dir, '..', '..', 'data', 'processed', 'train_images.csv')
base_processed_dir = os.path.join(dir, '..', '..', 'data', 'processed')


class ImageDataset(Dataset):
    def __init__(self, IMG_SHAPE, IMAGE_COL, LABEL_COL, csv_path: str = None):
        self.IMG_SHAPE = IMG_SHAPE
        self.IMAGE_COL = IMAGE_COL
        self.LABEL_COL = LABEL_COL
        # Allow overriding CSV via argument or env
        override = os.getenv('IMAGE_CSV')
        path_to_use = csv_path or override or csv_file_path
        self.data = pd.read_csv(path_to_use)
        # Optional: limit rows for faster warm-up if ENV set, e.g. IMAGE_LIMIT=50000
        limit_env = os.getenv('IMAGE_LIMIT')
        if limit_env:
            try:
                limit = int(limit_env)
                if limit > 0:
                    self.data = self.data.head(limit)
            except ValueError:
                pass

        self.transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
        

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        local_path = str(self.data.loc[idx, self.IMAGE_COL]).lstrip('/')  # allow leading slash
        # If CSV stores paths like "data/78332/xxx.jpg", resolve from processed base
        image_full_path = os.path.join(base_processed_dir, local_path)
        image = Image.open(image_full_path).convert('RGB')
        image = image.resize((self.IMG_SHAPE, self.IMG_SHAPE))
        image = self.transform(image)

        label = self.data.loc[idx, self.LABEL_COL]
        return image, label
    
    # def plot_model_archi(graphviz_path):
    #     os.environ["PATH"] += os.pathsep + graphviz_path
    #     data = ImageDataset(LABELS_DATA_PATH)
    #     indices = np.arange(len(data))
    #     train_indices, _ = train_test_split(indices, test_size=0.2, random_state=42)
    #     train_data = Subset(data, train_indices)
    #     train_loader = DataLoader(train_data, batch_size=10, shuffle=True)
    #     model = ImageClassifier().to(DEVICE)
    #     criterion = nn.CrossEntropyLoss()
    #     optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    #     text, _ = next(iter(train_loader))
    #     output = model(text.to(DEVICE))
    #     make_dot(output, params=dict(model.named_parameters()))