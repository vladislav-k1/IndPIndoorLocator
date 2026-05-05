# PyTorch dataset with map tile - spherical image pairs.

import os
import PIL
from PIL.Image import Image
from torch.utils.data import Dataset
from torchvision.transforms import transforms

class MapSphereDataSet(Dataset):
    def __init__(self, dataDirectory, transform=None):
        self.root = dataDirectory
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

        # Add all image pairs in dataDirectory to the dataset.
        for subdir in sorted(os.listdir(self.root)):
            subdirPath = os.path.join(self.root, subdir)
            map_path = os.path.join(subdirPath, "map.png")
            sphere_path = os.path.join(subdirPath, "sphere.jpg")
            coordinates_path = os.path.join(subdirPath, "coords.txt")
            self.samples.append({
                "pathM":map_path,
                "pathS":sphere_path,
                "pathL":coordinates_path,
                "dir":subdirPath
            })

    # Return number of map tile - spherical image pairs in the dataset
    def __len__(self):
        return len(self.samples)

    # Retrieves a specified map pair - spherical image pair from the dataset, it's building name and cartesian coordinates.
    def __getitem__(self, i):
        sample_paths = self.samples[i]
        map_tensor = self.transform(PIL.Image.open(sample_paths["pathM"]).convert("RGB"))
        sphere_tensor = self.transform(PIL.Image.open(sample_paths["pathS"]))
        with open(sample_paths["pathL"], "r") as f:
            building_name, x_coord, y_coord = f.readline().split(",")

        return {
            "X": map_tensor,
            "Y": sphere_tensor,
            "paths": sample_paths["dir"],
            "building_name": building_name,
            "x_coord": int(float(x_coord)),
            "y_coord": int(float(y_coord))
        }

