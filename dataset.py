import os
import json
from PIL import Image
from torch.utils.data import Dataset
import torch

class VeSVDataset(Dataset):
    def __init__(self, images_dir, annotations_path, split_path, transform=None):
        """
        Args:
            images_dir (str): Path to the folder containing all images (e.g., '/images').
            annotations_path (str): Path to the JSON file containing the array of objects.
            split_path (str): Path to the specific split text file (e.g., '/splits/train.txt').
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.images_dir = images_dir
        self.transform = transform
        
        with open(annotations_path, 'r', encoding='utf-8') as f:
            raw_annotations = json.load(f)

        self.annotations = {item["filename"]: item for item in raw_annotations}

        with open(split_path, 'r', encoding='utf-8') as f:
            self.filenames = [line.strip() for line in f if line.strip()]
        
        self.samples = [self.annotations[fname] for fname in self.filenames if fname in self.annotations]

        self.task_categories = self._extract_task_vocabularies()

    def _extract_task_vocabularies(self):
        categorical_keys = ["make", "model", "color", "type"]
        vocabularies = {}

        for key in categorical_keys:
            unique_values = sorted(list(set(str(sample.get(key, "unknown")) for sample in self.samples)))
            vocabularies[key] = {
                "classes": unique_values,
                "class_to_idx": {val: idx for idx, val in enumerate(unique_values)},
                "idx_to_class": {idx: val for idx, val in enumerate(unique_values)}
            }
        
        return vocabularies
    
    def get_task_classes(self, task_name):
        """Returns the list of all unique class names for a given categorical task."""
        if task_name in self.task_categories:
            return self.task_categories[task_name]["classes"]
        raise ValueError(f"Task '{task_name}' is not a registered categorical task. Choose from: {list(self.task_categories.keys())}")

    def encode_label(self, task_name, label_value):
        """Converts a string label into its numerical index for a specific task."""
        return self.task_categories[task_name]["class_to_idx"].get(str(label_value), 0)

    def decode_label(self, task_name, label_idx):
        """Converts a numerical index back to its original string label for a specific task."""
        return self.task_categories[task_name]["idx_to_class"].get(int(label_idx), "unknown")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        entry = self.samples[index]
        filename = entry["filename"]

        img_path = os.path.join(self.images_dir, filename)
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        make = entry.get("make", "unknown")
        model = entry.get("model", "unknown")
        color = entry.get("color", "unknown")
        vehicly_type = entry.get("type", "unknown")

        infrared = bool(entry.get("infrared", False))
        rear_view = bool(entry.get("rear_view", False))

        plate = entry.get("plate", "unknown")

        corners_raw = entry.get("corners", [])
        corners = [[c.get("x", 0.0), c.get("y", 0.0)] for c in corners_raw]
        corners_tensor = torch.tensor(corners, dtype=torch.float32)

        return {
            "image": image,
            "filename": filename,
            "tasks": {
                "make": make,
                "model": model,
                "color": color,
                "type": vehicly_type,
                "infrared": infrared,
                "rear_view": rear_view,
                "plate": plate,
                "corners": corners_tensor
            }
        }