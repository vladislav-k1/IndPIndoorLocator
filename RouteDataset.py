# PyTorch route dataset - contains spherical images for every node of the route

import os

import PIL
import torch
from PIL.Image import Image
from torch.utils.data import Dataset
from torchvision.transforms import transforms

class RouteDataset(Dataset):
    def __init__(self, dataDirectory, windowRange : tuple[int, int], transform=None):
        self.root = dataDirectory
        self.placeholder_map = torch.zeros(3, 256, 512)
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

        # Add all image pairs of current window in dataDirectory to the dataset.
        for subdir in range(windowRange[0], windowRange[1]):
            subdirPath = os.path.join(self.root, str(subdir))
            sphere_path = os.path.join(subdirPath, "sphere.jpg")
            coordinates_path = os.path.join(subdirPath, "coords.txt")
            self.samples.append({
                "pathS":sphere_path,
                "pathC":coordinates_path,
                "dir":subdirPath
            })

    # Return number of pairs in the dataset
    def __len__(self):
        return len(self.samples)

    # Retrieves specific pair from the dataset.
    def __getitem__(self, i):
        sample_paths = self.samples[i]
        sphere_tensor = self.transform(PIL.Image.open(sample_paths["pathS"]))
        with open(sample_paths["pathC"], "r") as f:
            x_coord, y_coord = f.readline().split(",")

        return {
            "X": self.placeholder_map,
            "Y": self.transform(PIL.Image.open(sample_paths["pathS"])),
            "paths": sample_paths["dir"],
            "building_name": sample_paths["pathC"].split("/")[-1],
            "x_coord": int(float(x_coord)),
            "y_coord": int(float(y_coord))
        }

