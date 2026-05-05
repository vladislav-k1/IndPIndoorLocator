# Investigate long-term impact of training dataset's age.
# Calculate ground truth ranks for 15 locations - with one set using old footage, another - new footage.
# Visualise the result as a scatter graph.


import math
from collections import OrderedDict
import torch
from torchvision.transforms import transforms
from MapSphereDataset import MapSphereDataSet
import c2de_model
import matplotlib.pyplot as plt

EPOCH_NUM = 72

def visualise(oldRankings : list, newRankings : list):
    plt.figure(figsize=(10, 10))
    plt.title("Long-term impact of training database's age")
    plt.xlabel("Old ranks of ground truths")
    plt.ylabel("New ranks of ground truths")
    plt.scatter(oldRankings, newRankings)
    plt.savefig("ageImpact.svg")
    pass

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

# Initialise PyTorch testing dataset with 20% of map tile - spherical image pairs.
testing_dataset_old = MapSphereDataSet("testingAgeEffect/oldDataset", data_transforms)
testing_dataset_new = MapSphereDataSet("testingAgeEffect/newDataset", data_transforms)
torch.manual_seed(2026)

test_loader_old = torch.utils.data.DataLoader(testing_dataset_old, batch_size=4, shuffle=False, drop_last=False, num_workers=1, pin_memory=False)
test_loader_new = torch.utils.data.DataLoader(testing_dataset_new, batch_size=4, shuffle=False, drop_last=False, num_workers=1, pin_memory=False)

opt = TrainingOptions()
model = c2de_model.cd2eFinalModel(opt)

weightsModel = f"models/epochs120/location_model_epoch_{EPOCH_NUM}.pth"
weights_dict = torch.load(weightsModel, map_location=torch.device("cpu"))
# Remove redundant information from weights model
# CUDA training leaves redundant data that has to be removed for cross-compatibility with non-CUDA execution
clean_state_dict = OrderedDict(weights_dict)
if not(torch.cuda.is_available()):
    clean_state_dict = OrderedDict()
    for i, j in weights_dict.items():
        name = i.replace("module.", "")
        clean_state_dict[name] = j

model.netR.load_state_dict(clean_state_dict)
model.netR.eval() # Turn off dropout, lock batch normalisation

sphere_vectors_old = []
pair_paths_old = []
pair_buildingNames_old = []
pair_xcoords_old = []
pair_ycoords_old = []

sphere_vectors_new = []
pair_paths_new = []
pair_buildingNames_new = []
pair_xcoords_new = []
pair_ycoords_new = []

print("Calculating feature vectors for all testing input spheres...")
with torch.no_grad():
    for b in test_loader_old:
        model.set_input(b) # Load batch_size map-sphere pairs to memory
        model.forward() # Calculate feature vectors for every map and sphere in memory
        # Save the map and sphere vectors into RAM
        sphere_vectors_old.append(model.Y_o.cpu())
        pair_paths_old.extend(b["paths"])
        pair_buildingNames_old.extend(b["building_name"])
        pair_xcoords_old.extend(b["x_coord"])
        pair_ycoords_old.extend(b["y_coord"])

    for b in test_loader_new:
        model.set_input(b)  # Load batch_size map-sphere pairs to memory
        model.forward()  # Calculate feature vectors for every map and sphere in memory
        # Save the map and sphere vectors into RAM
        sphere_vectors_new.append(model.Y_o.cpu())
        pair_paths_new.extend(b["paths"])
        pair_buildingNames_new.extend(b["building_name"])
        pair_xcoords_new.extend(b["x_coord"])
        pair_ycoords_new.extend(b["y_coord"])

    sphere_vectors_old = torch.cat(sphere_vectors_old, dim=0)
    sphere_vectors_new = torch.cat(sphere_vectors_new, dim=0)
    print(f"Extracted {len(sphere_vectors_old)} old feature vector pairs.")

    oldRanks = []
    newRanks = []
    for truthSphere in range(len(sphere_vectors_old)):
        print(f"Loading {pair_buildingNames_old[truthSphere]} vector database...")
        building_database = torch.load(f"slidingWindowCorridors/buildingTensors/{pair_buildingNames_old[truthSphere]}.pth")
        building_map_vectors = building_database["map_vectors"]
        building_map_coords = building_database["map_coords"]
        print(f"{pair_buildingNames_old[truthSphere]} vector database loading completed!")

        # Calculate distances from every sphere to every map.
        distances_old = 2 - 2 * torch.matmul(sphere_vectors_old, building_map_vectors.permute(1, 0))
        distances_new = 2 - 2 * torch.matmul(sphere_vectors_new, building_map_vectors.permute(1, 0))

        sphere_distances_old = distances_old[truthSphere]  # An array with values representing distance from sphere i to every map.
        _, sorted_indices = torch.sort(sphere_distances_old, descending=False)  # Find the closest maps to truthSphere.
        guesses_old = sorted_indices.tolist()  # Select top 10 choices made by the model for graph plotting.

        sphere_distances_new = distances_new[truthSphere]  # An array with values representing distance from sphere i to every map.
        _, sorted_indices = torch.sort(sphere_distances_new, descending=False)  # Find the closest maps to truthSphere.
        guesses_new = sorted_indices.tolist()  # Select top 10 choices made by the model for graph plotting.

        oldRank = -1
        newRank = -1
        truthGuessDistanceOld = 999
        truthGuessDistanceNew = 999

        for rank, guess_id in enumerate(guesses_old):
            # Checking if current location is close enough to GT to be considered a correct guess
            estimateX, estimateY = building_map_coords[guess_id]
            gtX, gtY = pair_xcoords_old[truthSphere], pair_ycoords_old[truthSphere]
            if (estimateX == gtX) and (estimateY == gtY):
                oldRank = rank
                truthGuessDistanceOld = math.sqrt((gtX - estimateX) ** 2 + (gtY - estimateY) ** 2)
                oldRanks.append(oldRank)
                break

        for rank, guess_id_new in enumerate(guesses_new):
            newEstimateX, newEstimateY = building_map_coords[guess_id_new]
            newgtX, newgtY = pair_xcoords_new[truthSphere], pair_ycoords_new[truthSphere]
            if (newEstimateX == newgtX) and (newEstimateY == newgtY):
                newRank = rank
                truthGuessDistanceNew = math.sqrt((newgtX - newEstimateX) ** 2 + (newgtY - newEstimateY) ** 2)
                newRanks.append(newRank)
                break

        print(f"Old rank: {oldRank}, new rank: {newRank}")
        print(f"Old distance: {sphere_distances_old[guess_id].item()}\nNew distance: {sphere_distances_new[guess_id_new].item()}\n----------\n")
    visualise(oldRanks, newRanks)
