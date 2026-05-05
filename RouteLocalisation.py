import math
import os
from collections import OrderedDict

import numpy as np
import torch
from matplotlib import pyplot as plt
from torchvision.transforms import transforms
import c2de_model
import cv2

from RouteDataset import RouteDataset

EXPORT_DIMENSIONS = (1024, 512)
EPOCH_NUM = 72

MIN_NODE_COUNT = 1
MAX_NODE_COUNT = 10
MAX_NODE_DISTANCE = 80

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

# Read coordinates of all Ground Truth waypoints for a route
def readGT(directory) -> list[tuple[int, int]]:
    gtCoordinates = []
    frames = sorted(os.listdir(directory), key=int)
    for frame in frames:
        with open(f"{directory}/{frame}/coords.txt", "r") as f:
            coordLine = f.readline()
            x, y = coordLine.split(",")
            x = int(float(x))
            y = int(float(y))
            gtCoordinates.append((x, y))
    return gtCoordinates


# Find all subroutes possible on the map where nodes are defined by "gtCoordinates"
def findRoutes(GTCoordinates, routeLength):
    adjacentNodes = {}

    # Find all nodes adjacent to every node
    for x, y in GTCoordinates:
        adjacentNodes.__setitem__((x,y), [])
        for x2, y2 in GTCoordinates:
            if x == x2 and y == y2:
                continue
            if math.sqrt((x2 - x)**2 + (y2 - y)**2) <= MAX_NODE_DISTANCE:
                adjacentNodes[(x, y)].append((x2, y2))
        adjacentNodes[(x, y)].sort(key=lambda coord: math.sqrt((x - coord[0]) ** 2 + (y - coord[1]) ** 2))
        adjacentNodes[(x, y)] = adjacentNodes[(x, y)][:3]

    # Generate routes of size 1
    routes = list[list[tuple[int, int]]]()
    for x, y in adjacentNodes:
        routes.append([(x, y)])

    # To every route's end, add the next possible route
    # (the next node can't be a node that already exists in the route)
    for l in range(1, routeLength):
        newRoutes = []
        # For every last node in a route, append adjacent node
        for r in routes:
            endNode = r[-1]
            for n in adjacentNodes[endNode]:
                if not(n in r):
                    newRoute = r.copy()
                    newRoute.append(n)
                    newRoutes.append(newRoute)
        routes = newRoutes

    return routes

# Create frames for localisation visualisation video
def visualise(buildingName, gtRoute, predictedRoute, mapNodes):
    frames = []
    for frame in range(0, len(predictedRoute)):
        # Open full map of the ground truth's building plan
        mapPlot = cv2.imread(f"slidingWindowCorridors/{buildingName}.jpg", cv2.IMREAD_UNCHANGED)
        # Plot all nodes on the map
        for n in mapNodes:
            cv2.circle(mapPlot, n, 10, (0, 130, 250), cv2.FILLED)

        for n in range(0, frame+1):
            cv2.circle(mapPlot, predictedRoute[n], 20, (255, 0, 0), thickness=cv2.FILLED) # Plot the predicted node

        for n in range(0, frame+1):
            cv2.circle(mapPlot, gtRoute[n + WINDOW_SIZE - 1], 10, (0, 255, 0), thickness=cv2.FILLED)  # Plot the ground truth node

        # Add rendered frame to list of frames for the video, 3 frames per stage - video is rendered at 1fps.
        frames.append(mapPlot)
        frames.append(mapPlot.copy())
        frames.append(mapPlot.copy())

    return frames

def saveProgressVideo(buildingName, routeN, frames):
    frameWidth = frames[0].shape[1]
    frameHeight = frames[0].shape[0]

    outputVideo = cv2.VideoWriter(f"visualised_route_guesses/progress_{buildingName}_{routeN}.mp4", cv2.VideoWriter_fourcc(*'mp4v'), 1, (frameWidth, frameHeight))
    for f in frames:
        outputVideo.write(f)
    outputVideo.release()

# Aligns Ground Truth coordinates of every node in the route to building map coordinates
def alignTestRouteNodes(buildingName : str, routeIndex : int) -> list[tuple[int, int]]:
    GTNodes = readGT(f"routes/{buildingName}/{routeIndex + 1}")
    for itrn, testNode in enumerate(GTNodes):
        closest_map_node_id = -1
        closest_map_node_distance = 999999
        for i, mapNode in enumerate(building_map_coords):
            dist = math.sqrt((mapNode[0] - testNode[0]) ** 2 + (mapNode[1] - testNode[1]) ** 2)
            if dist < closest_map_node_distance:
                closest_map_node_distance = dist
                closest_map_node_id = i
        GTNodes[itrn] = building_map_coords[closest_map_node_id]
    return GTNodes

# Plot charts for:
# 1. Prediction accuracy with different "window" sizes
# 2. Error mean for different "window" sizes
# 3. Error standard deviation for different "window" sizes
def comparisonChart(totalGuessCount: list[int],
                    preciseGuessCount: list[int],
                    twoNodesDistanceCount: list[int],
                    threeNodesDistanceCount: list[int],
                    fourNodesDistanceCount: list[int],
                    fiveNodesDistanceCount: list[int],
                    meanNodeDistance: list[float],
                    stdNodeDistance: list[float]):
    plt.figure(figsize=(10, 5))
    plt.title("Multi-input location finding accuracy for different window sizes")
    plt.xlabel("Window size")
    plt.ylabel("Guess rate (0.0 - 1.0)")

    windowSizes = []
    preciseGuessPercentages = [] # Model's prediction exactly matches the ground truth
    twoNodesGuessPercentages = [] # Model's prediction is no further than 2 maximum node distances from the source
    threeNodesGuessPercentages = [] # Model's prediction is no further than 3 maximum node distances from the source
    fourNodesGuessPercentages = [] # Model's prediction is no further than 4 maximum node distances from the source
    fiveNodesGuessPercentages = [] # Model's prediction is no further than 5 maximum node distances from the source
    for i, g in enumerate(totalGuessCount):
        windowSizes.append(MIN_NODE_COUNT + i)
        preciseGuessPercentages.append(preciseGuessCount[i] / g)
        twoNodesGuessPercentages.append(twoNodesDistanceCount[i] / g)
        threeNodesGuessPercentages.append(threeNodesDistanceCount[i] / g)
        fourNodesGuessPercentages.append(fourNodesDistanceCount[i] / g)
        fiveNodesGuessPercentages.append(fiveNodesDistanceCount[i] / g)

    plot1 = plt.plot(windowSizes, preciseGuessPercentages, marker='x', linestyle='-', markersize=5, color='r', label="Exact match")
    plot2 = plt.plot(windowSizes, twoNodesGuessPercentages, marker='x', linestyle='-', markersize=5, color='g', label="<=2 nodes away")
    plot3 = plt.plot(windowSizes, threeNodesGuessPercentages, marker='x', linestyle='-', markersize=5, color='b',
                     label="<=3 nodes away")
    plot4 = plt.plot(windowSizes, fourNodesGuessPercentages, marker='x', linestyle='-', markersize=5, color='c',
                     label="<=4 nodes away")
    plot5 = plt.plot(windowSizes, fiveNodesGuessPercentages, marker='x', linestyle='-', markersize=5, color='m',
                     label="<=5 nodes away")

    plt.legend([plot1[0], plot2[0], plot3[0], plot4[0], plot5[0]], ['Exact match', '<=2 nodes away', '<=3 nodes away', '<=4 nodes away', '<=5 nodes away'], loc='upper left')
    plt.grid()
    plt.savefig("detectionAccuracy.svg")


    plt.figure(figsize=(10, 5))
    plt.title("Mean error value")
    plt.xlabel("Window size")
    plt.ylabel("Mean error, px")
    plotErrMean = plt.plot(windowSizes, meanNodeDistance, marker='x', linestyle='-', markersize=5, color='b')
    plt.legend([plotErrMean[0]], ['Error distance'], loc='upper right')
    plt.grid()
    plt.savefig("errorMean.svg")

    plt.figure(figsize=(10, 5))
    plt.title("Error value standard deviation")
    plt.xlabel("Window size")
    plt.ylabel("St.d., px")
    plotErrStD = plt.plot(windowSizes, stdNodeDistance, marker='x', linestyle='-', markersize=5, color='b')
    plt.legend([plotErrStD[0]], ['Error distance'], loc='upper right')
    plt.grid()
    plt.savefig("errorStD.svg")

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

opt = TrainingOptions()
model = c2de_model.cd2eFinalModel(opt)
model.netR.load_state_dict(clean_state_dict)
model.netR.eval()  # Turn off dropout, lock batch normalisation

totalGuesses = []
preciseGuesses = []
twoNodesRadiusError = []
threeNodesRadiusError = []
fourNodesRadiusError = []
fiveNodesRadiusError = []
meanRadiusError = []
stdRadiusError = []

# Windows of size WINDOW_SIZE are processed
for WINDOW_SIZE in range(MIN_NODE_COUNT, MAX_NODE_COUNT + 1):
    currentRouteTotalGuessCount = 0
    currentRoutePreciseGuessCount = 0
    currentRouteTwoNodesRadiusError = 0
    currentRouteThreeNodesRadiusError = 0
    currentRouteFourNodesRadiusError = 0
    currentRouteFiveNodesRadiusError = 0
    errors = []
    for building in os.listdir("routes"):
        # Get the size of full map image - for later visualisation
        mapPlot = cv2.imread(f"slidingWindowCorridors/{building}.jpg", cv2.IMREAD_UNCHANGED)
        mapSize = mapPlot.shape

        # Get feature vectors of all map tiles for current building plan
        print(f"Loading {building} vector database...")
        building_database = torch.load(f"slidingWindowCorridors/buildingTensors/{building}.pth")
        building_map_vectors = building_database["map_vectors"]
        building_map_coords = building_database["map_coords"]
        print(f"{building} vector database loading completed!")

        # Get all testing routes for the building
        testingRoutes = os.listdir(f"routes/{building}")
        testingRoutes.sort(key=int)

        # Calculate all candidate routes for the building
        all_nodes = readGT(f"slidingWindowCorridors/output/{building}")
        candidate_routes = findRoutes(all_nodes, WINDOW_SIZE)

        os.makedirs("visualised_route_guesses", exist_ok=True)

        # Process every testing route
        for itr, testingRoute in enumerate(testingRoutes):
            predictions = []
            videoFrames = []
            # Read the Ground Truth of the testing route and align its nodes to sliding window map nodes
            routeGT = alignTestRouteNodes(building, itr)

            nodes_in_current_route = len(os.listdir(f"routes/{building}/{itr+1}"))

            for windowStartIndex in range(1, nodes_in_current_route - WINDOW_SIZE + 1):
                print(f"Calculating feature vectors for window {windowStartIndex}-{windowStartIndex + WINDOW_SIZE} on the route...")
                # Calculate feature vectors for spherical images of current window
                route_dataset = RouteDataset(f"routes/{building}/{itr+1}", (windowStartIndex, windowStartIndex + WINDOW_SIZE), data_transforms)
                route_dataset_loader = torch.utils.data.DataLoader(route_dataset, batch_size=4, shuffle=False, drop_last=False, num_workers=1, pin_memory=False)
                sphere_vectors = []
                with torch.no_grad():
                    for b in route_dataset_loader:
                        model.set_input(b)  # Load batch_size map-sphere pairs to memory
                        model.forward()  # Calculate feature vectors for every map and sphere in memory
                        # Save the map and sphere vectors into RAM
                        sphere_vectors.append(model.Y_o.cpu())
                    sphere_vectors = torch.cat(sphere_vectors, dim=0)

                # Calculate score by comparing all testing route image - ground truth vector pairs
                best_route = None
                best_route_score = 999.0
                for candidateRoute in candidate_routes:
                    current_score = 0.0
                    for t in range(WINDOW_SIZE):
                        current_node = candidateRoute[t]
                        map_vector = building_map_vectors[building_map_coords.index(current_node)]
                        sphere_vector = sphere_vectors[t]
                        distance = 2 - 2 * torch.matmul(sphere_vector, map_vector.unsqueeze(1))
                        current_score += distance.item()
                    if current_score < best_route_score:
                        best_route = candidateRoute
                        best_route_score = current_score
                predictions.append(best_route[WINDOW_SIZE-1])

                x_diff = best_route[WINDOW_SIZE - 1][0] - routeGT[windowStartIndex + WINDOW_SIZE - 2][0]
                y_diff = best_route[WINDOW_SIZE - 1][1] - routeGT[windowStartIndex + WINDOW_SIZE - 2][1]
                currentRouteTotalGuessCount += 1
                error_dist = math.sqrt((x_diff ** 2) + (y_diff ** 2))
                errors.append(error_dist)
                if routeGT[windowStartIndex + WINDOW_SIZE - 2] == best_route[WINDOW_SIZE - 1]:
                    currentRoutePreciseGuessCount += 1
                if error_dist <= MAX_NODE_DISTANCE * 2:
                    currentRouteTwoNodesRadiusError += 1
                if error_dist <= MAX_NODE_DISTANCE * 3:
                    currentRouteThreeNodesRadiusError += 1
                if error_dist <= MAX_NODE_DISTANCE * 4:
                    currentRouteFourNodesRadiusError += 1
                if error_dist <= MAX_NODE_DISTANCE * 5:
                    currentRouteFiveNodesRadiusError += 1
            # Plot routeGT and best_route routes on full map using cv2
            videoFrames = visualise(building, routeGT, predictions, all_nodes)
            saveProgressVideo(building, itr, videoFrames)
    totalGuesses.append(currentRouteTotalGuessCount)
    preciseGuesses.append(currentRoutePreciseGuessCount)
    twoNodesRadiusError.append(currentRouteTwoNodesRadiusError)
    threeNodesRadiusError.append(currentRouteThreeNodesRadiusError)
    fourNodesRadiusError.append(currentRouteFourNodesRadiusError)
    fiveNodesRadiusError.append(currentRouteFiveNodesRadiusError)
    meanRadiusError.append(np.mean(errors))
    stdRadiusError.append(np.std(errors))

comparisonChart(totalGuesses, preciseGuesses, twoNodesRadiusError, threeNodesRadiusError, fourNodesRadiusError, fiveNodesRadiusError, meanRadiusError, stdRadiusError)

print(f"Total guesses: {totalGuesses}")
print(f"Precise guesses: {preciseGuesses}")
print(f"2 node radius error: {twoNodesRadiusError}")
print(f"3 node radius error: {threeNodesRadiusError}")
print(f"4 node radius error: {fourNodesRadiusError}")
print(f"5 node radius error: {fiveNodesRadiusError}")
print(f"Mean error: {meanRadiusError}")
print(f"St.D. error: {stdRadiusError}")
