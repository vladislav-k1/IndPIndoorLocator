# Calculate feature vectors for all sliding windows map tiles, that should already be processed using the Polar Converter script.

from collections import OrderedDict

import time
import torch
from torchvision.transforms import transforms
from MapTensorCalculationDataset import MapTensorCalculationDataset
import c2de_model

WEIGHTS_MODEL_PATH = f"models/epochs120/location_model_epoch_72.pth"
BUILDING_DIRECTORIES_PATH = "slidingWindowCorridors"

class TrainingOptions:
    def __init__(self):
        self.isTrain = False
        self.input_c = 3
        self.r_model = "SAFA"
        self.polar = True
        self.gpu_ids = [0] if torch.cuda.is_available() else []
        self.sa_num = 8
        self.channel_num = 256
        self.name = "indoorLocator"
        self.preprocess = "none"
        self.seed = 2026
        self.batch_size = 16
        self.checkpoints_dir = "./checkpoints"

# Resize input images to 512x256 -> convert them to tensors -> normalise their pixel values
data_transforms = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

weights_dict = torch.load(WEIGHTS_MODEL_PATH, map_location=torch.device("cpu"))
# Remove redundant information if training was done using CUDA but testing is on non-CUDA hardware
clean_state_dict = OrderedDict(weights_dict)
if not(torch.cuda.is_available()):
    clean_state_dict = OrderedDict()
    for i, j in weights_dict.items():
        name = i.replace("module.", "")
        clean_state_dict[name] = j

opt = TrainingOptions()
model = c2de_model.cd2eFinalModel(opt)

model.netR.load_state_dict(clean_state_dict)
model.netR.eval()


buildingDirs = ["mvb_3_floor", "mvb_4_floor", "mvb_floor_2", "qb_floor_1", "qb_g_floor"]
for buildingDir in buildingDirs:
    mapTensorCalculationDataset = MapTensorCalculationDataset(f"{BUILDING_DIRECTORIES_PATH}/output/{buildingDir}", data_transforms)
    map_loader = torch.utils.data.DataLoader(mapTensorCalculationDataset, batch_size=16, shuffle=False, drop_last=False,
                                              num_workers=2, pin_memory=True)
    map_vectors = []
    map_coords = []

    with torch.no_grad():
        startT = time.time()
        for n, b in enumerate(map_loader):
            print(f"Started batch {n}/{len(map_loader)}, {buildingDir}")
            model.set_input(b) # Load batch_size map-sphere pairs to memory
            model.forward() # Calculate feature vectors for every map and sphere in memory
            # Save the map and sphere vectors into RAM
            map_vectors.append(model.X_o.cpu())
            for i in range(len(b["x_coord"])):
                map_coords.append((b["x_coord"][i].item(), b["y_coord"][i].item()))
            print(f"Finished batch {n}/{len(map_loader)}")

        endT = time.time()
        print(f"Time taken to process {buildingDir}: {endT - startT}")
        map_vectors = torch.cat(map_vectors, dim=0)
        print(f"Extracted feature vectors for {len(map_vectors)} map tiles.")
        torch.save({"map_vectors": map_vectors,
                   "map_coords": map_coords}, f"{BUILDING_DIRECTORIES_PATH}/buildingTensors/{buildingDir}.pth")

