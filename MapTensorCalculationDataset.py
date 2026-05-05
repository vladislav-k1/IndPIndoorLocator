# PyTorch dataset with map tiles - used only for calculating "sliding window" map tile feature vectors.

import os

import PIL
import torch
from PIL.Image import Image
from torch.utils.data import Dataset
from torchvision.transforms import transforms

class MapTensorCalculationDataset(Dataset):
    def __init__(self, dataDirectory, transform=None):
        self.root = dataDirectory
        self.placeholder_sphere = torch.zeros(3, 256, 512)  # Empty spherical image - does not exist
        self.samples = []

        # Backup transformation - if transformation hasn't been supplied as an argument, then create a new one:
        # Resize input images to 512x256 -> convert them to tensors -> normalise their pixel values
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((256, 512)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        else:
            self.transform = transform

        # Add all map tiles in dataDirectory to the dataset.
        locationDirs = [l for l in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, l))]
        locationDirs.sort(key=int)
        for subdir in locationDirs:
            subdirPath = os.path.join(self.root, subdir)
            map_path = os.path.join(subdirPath, "map.png")
            coordinates_path = os.path.join(subdirPath, "coords.txt")
            self.samples.append({
                "pathM":map_path,
                "pathC":coordinates_path,
                "dir":subdirPath
            })

    # Return number of map tiles in the dataset
    def __len__(self):
        return len(self.samples)

    # Retrieves a specified map tile feature vector, it's building name and cartesian coordinates.
    def __getitem__(self, i):
        sample_paths = self.samples[i]
        map_tensor = self.transform(PIL.Image.open(sample_paths["pathM"]).convert("RGB"))
        with open(sample_paths["pathC"], "r") as f:
            x_coord, y_coord = f.readline().split(",")

        return {
            "X": map_tensor,
            "Y": self.placeholder_sphere,
            "paths": sample_paths["dir"],
            "building_name": sample_paths["pathC"].split("/")[-1],
            "x_coord": int(float(x_coord)),
            "y_coord": int(float(y_coord))
        }

