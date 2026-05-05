# Test different epochs. Returns top1, top5 and top10 scores for every epoch in range defined.
# Test: every spherical photo in the testing set is compared to all map tiles in the testing set,

from collections import OrderedDict

import torch
from torchvision.transforms import transforms
from MapSphereDataset import MapSphereDataSet
import c2de_model

FIRST_EPOCH = 70
LAST_EPOCH = 120
RANK_FILE_OUTPUT_PATH = "models/epochTrials.txt"
EPOCH_FILES_DIRECTORY = "models/epochs120"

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
        self.batch_size = 4
        self.checkpoints_dir = "./checkpoints"

# Resize input images to 512x256 -> convert them to tensors -> normalise their pixel values
data_transforms = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Initialise PyTorch testing dataset with 20% of map tile - spherical image pairs.
testing_dataset = MapSphereDataSet("testingDataset", data_transforms)
torch.manual_seed(2026)

test_loader = torch.utils.data.DataLoader(testing_dataset, batch_size=16, shuffle=False, drop_last=True, num_workers=2, pin_memory=True)

opt = TrainingOptions()
model = c2de_model.cd2eFinalModel(opt)

# Trial epoch with epoch_num number
def trial_epoch(epoch_num):
    weightsModel = f"{EPOCH_FILES_DIRECTORY}/location_model_epoch_{epoch_num}.pth"
    weights_dict = torch.load(weightsModel, map_location=torch.device("cpu"))

    # Remove redundant information if training was done using CUDA, but testing utilises non-CUDA hardware
    if not(torch.cuda.is_available()):
        clean_dict = OrderedDict()
        for i, j in weights_dict.items():
            name = i.replace("module.", "")
            clean_dict[name] = j
    else:
        clean_dict = OrderedDict(weights_dict)

    model.netR.load_state_dict(clean_dict)
    model.netR.eval()

    map_vectors = []
    sphere_vectors = []
    print(f"Calculating feature vectors with epoch {epoch_num}...")
    with torch.no_grad():
        for b in test_loader:
            # Load batch_size map-sphere pairs to memory
            model.set_input(b)
            # Calculate feature vectors for every map and sphere in memory
            model.forward()
            # Save the map tile and spherical photo feature vectors to RAM
            map_vectors.append(model.X_o.cpu())
            sphere_vectors.append(model.Y_o.cpu())

        map_vectors = torch.cat(map_vectors, dim=0)
        sphere_vectors = torch.cat(sphere_vectors, dim=0)
        print(f"Calculated {len(map_vectors)} feature vector pairs with epoch {epoch_num}.")

        print("Calculating prediction accuracy...")
        top1_correct = 0
        top5_correct = 0
        top10_correct = 0
        distances = 2 - 2 * torch.matmul(sphere_vectors, map_vectors.permute(1, 0))

        for truthSphere in range(len(sphere_vectors)):
            sphere_distances = distances[truthSphere] # An array with values representing distance from truthSphere to every map.
            _, sorted_indices = torch.sort(sphere_distances, descending=False) # Find the closest maps to truthSphere.
            rank_of_correct = sorted_indices.tolist().index(truthSphere)

            # Increment corresponding top-* value
            if rank_of_correct < 1:
                top1_correct += 1
            if rank_of_correct < 5:
                top5_correct += 1
            if rank_of_correct < 10:
                top10_correct += 1

    with open(RANK_FILE_OUTPUT_PATH, "a") as els:
        print(f"Epoch {epoch_num}: Top-1: {top1_correct}; top-5: {top5_correct}; top-10: {top10_correct}.\n")
        els.write(f"Epoch {epoch_num}: Top-1: {top1_correct}; top-5: {top5_correct}; top-10: {top10_correct}.\n")

for e in range(FIRST_EPOCH, LAST_EPOCH + 1, 1):
    trial_epoch(e)