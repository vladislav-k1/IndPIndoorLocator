# 1. Calculate feature vectors for spherical photos from the testing set,
# 2. For every spherical photo, estimate the matching map tile (using pre-calculated feature vector file for required building plan)
# 3. For every spherical photo, visualise top-10 predictions made by model + building plan heatmap.
# 4. Return top1, top5 and top10 scores.
# 5. Save heatmap for every localisation scenario.


import math
import os
from collections import OrderedDict
import numpy as np
import torch
from torchvision.transforms import transforms
from MapSphereDataset import MapSphereDataSet
import c2de_model
from PIL import Image
import matplotlib.pyplot as plt
import cv2

EPOCH_NUM = 72 # Epoch number to be used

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

# Save a building plan heatmap (from the least confident choices in blue to the
# most confident choices in red).
def visualise(buildingName, groundTruth, topCoordinates, topDistances, outputName):
    # Open full map of the ground truth's building plan
    mapPlot = cv2.imread(f"slidingWindowCorridors/{buildingName}.jpg", cv2.IMREAD_UNCHANGED)
    # Create a new layer for heatmap elements
    heatLayer = mapPlot.copy()
    # Normalise prediction distances
    minDistance = np.min(topDistances)
    maxDistance = np.max(topDistances)
    distanceDifference = maxDistance - minDistance
    normalisedDistances = np.flip(topDistances, axis=0)
    normalisedDistances = (normalisedDistances - minDistance) / distanceDifference

    # Generate heatmap circles - from blue to red.
    for n, coords in enumerate(reversed(topCoordinates)):
        colourB = int(normalisedDistances[n] * 255)
        colourG = 0
        colourR = int((1 - normalisedDistances[n]) * 255)
        circleColour = (colourB, colourG, colourR)
        cv2.circle(img=heatLayer, center=coords, radius=200, color=circleColour, thickness=cv2.FILLED)
    # Add heat layer to the main image, with a transparency effect.
    mapPlot = cv2.addWeighted(heatLayer, 0.45, mapPlot, 0.55, 0)
    # Add the choice of most confidence made by the model(in green)
    cv2.circle(mapPlot, topCoordinates[0], 50, (0, 255, 0), thickness=cv2.FILLED)
    # Add ground truth (a small circle)
    cv2.circle(mapPlot, groundTruth, 10, (190, 200, 20), thickness=cv2.FILLED)
    # Save the image
    cv2.imwrite(outputName, mapPlot)

# Initialise PyTorch testing dataset with 20% of map tile - spherical image pairs.
testing_dataset = MapSphereDataSet("testingDataset", data_transforms)
torch.manual_seed(2026)

test_loader = torch.utils.data.DataLoader(testing_dataset, batch_size=16, shuffle=False, drop_last=False, num_workers=2, pin_memory=True)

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
model.netR.eval()

sphere_vectors = []
pair_paths = []
pair_buildingNames = []
pair_xcoords = []
pair_ycoords = []

with torch.no_grad():
    for b in test_loader:
        model.set_input(b) # Load batch_size map-sphere pairs to memory
        model.forward() # Calculate feature vectors for every map and sphere in memory
        # Save the map and sphere vectors into RAM
        sphere_vectors.append(model.Y_o.cpu())
        pair_paths.extend(b["paths"])
        pair_buildingNames.extend(b["building_name"])
        pair_xcoords.extend(b["x_coord"])
        pair_ycoords.extend(b["y_coord"])

    sphere_vectors = torch.cat(sphere_vectors, dim=0)
    print(f"Extracted {len(sphere_vectors)} feature vector pairs.")

    # Used to calculate prediction accuracy
    top1_correct = 0
    top5_correct = 0
    top10_correct = 0

    for truthSphere in range(len(sphere_vectors)):
        # Define truth (input sphere image for which map tiles will be predicted)
        print(f"Loading {pair_buildingNames[truthSphere]} vector database...")
        building_database = torch.load(f"slidingWindowCorridors/buildingTensors/{pair_buildingNames[truthSphere]}.pth")
        building_map_vectors = building_database["map_vectors"]
        building_map_coords = building_database["map_coords"]
        print(f"{pair_buildingNames[truthSphere]} vector database loading completed!")

        # Calculate distances from every sphere to every map.
        distances = 2 - 2 * torch.matmul(sphere_vectors, building_map_vectors.permute(1, 0))

        sphere_distances = distances[truthSphere] # An array representing distances from sphere i to every map.
        _, sorted_indices = torch.sort(sphere_distances, descending=False) # Find the maps closest to truthSphere.
        guesses = sorted_indices.tolist()  # Select top 10 choices made by the model for graph plotting.

        # Plot the top map tiles for current sphere
        plt.figure(figsize=(15, 8))
        plt.suptitle("Input sphere and the model's map predictions")
        # Show the input spherical photo
        subplot_sphere = plt.subplot(3, 5, (1, 5))
        sphere_img = Image.open(os.path.join(pair_paths[truthSphere], "sphere.jpg"))
        subplot_sphere.imshow(sphere_img)
        subplot_sphere.axis("off")

        topDistances = np.array([])
        locationFound = False
        truthDisplayed = False
        for rank, guess_id in enumerate(guesses):
            # Checking if estimation returned ground truth coordinates
            estimateX, estimateY = building_map_coords[guess_id]
            gtX, gtY = pair_xcoords[truthSphere], pair_ycoords[truthSphere]
            truthGuessDistance = math.sqrt((gtX - estimateX) ** 2 + (gtY - estimateY) ** 2)
            topDistances = np.append(topDistances, sphere_distances[guess_id].item())
            if (not locationFound) and (estimateX == gtX) and (estimateY == gtY):
                if rank == 0:
                    top1_correct += 1
                if rank <= 4:
                    top5_correct += 1
                if rank <= 9:
                    top10_correct += 1
                locationFound = True

            # Add 10 most confident choices to matplotlib visualisation
            if rank <= 9:
                map_guess = plt.subplot(3, 5, 6 + rank)
                map_img = Image.open(f"slidingWindowCorridors/output/{pair_buildingNames[truthSphere]}/{guess_id + 1}/map.png")
                map_guess.imshow(map_img)
                if (estimateX == gtX) and (estimateY == gtY) and (not truthDisplayed):
                    map_guess.set_title(f"Rank: {rank} (truth)\nDistance: {sphere_distances[guess_id].item()}")
                    truthDisplayed = True
                else:
                    map_guess.set_title(f"Rank: {rank}\nDistance: {sphere_distances[guess_id].item()}")
                map_guess.set_xticks([])
                map_guess.set_yticks([])

        plt.tight_layout()
        os.makedirs("visualised_sw_model_guesses", exist_ok=True)
        plt.savefig(f"visualised_sw_model_guesses/visualised_model_guesses_truth{truthSphere}.png")
        plt.close()

        guessCoordinates = []
        for g in guesses:
            x, y = building_map_coords[g]
            guessCoordinates.append((int(x), int(y)))
        visualise(pair_buildingNames[truthSphere], (pair_xcoords[truthSphere].item(), pair_ycoords[truthSphere].item()),
                  guessCoordinates, topDistances, f"visualised_sw_model_guesses/visualised_guess_heatmap_{truthSphere}.jpg")

    print(f"Testing set: {len(sphere_vectors)} spherical photos.")
    print(f"Top-1: {top1_correct}; top-5: {top5_correct}; top-10: {top10_correct}.\n")
