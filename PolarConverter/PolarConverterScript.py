import os
import random

import cv2
import numpy as np
import piexif

OUTPUT_WIDTH = 1024
pathNum = 1

# Aligns polar map tile according to camera heading
def align_map(inputPT, camHeading):
    h, w, _ = inputPT.shape
    ppD = w / 360 # Pixels per degree
    current_north = int(0.75 * w)
    shift_required = int((w / 2) - current_north)
    heading_shift = int(camHeading * ppD)
    total_shift = shift_required - heading_shift
    aligned_map = np.roll(inputPT, total_shift, axis=1)
    return aligned_map

# Converts map tile from cartesian to polar system
def cartesian_to_polar(inputCT, pH, pW):
    mapCenter = (int(inputCT.shape[1] / 2), int(inputCT.shape[0] / 2))
    mapRadius = min(mapCenter[0], mapCenter[1])
    outputPT = cv2.warpPolar(inputCT, (pH, pW), mapCenter, mapRadius, cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS)
    # Rotate and flip the polar map
    outputPT = cv2.rotate(outputPT, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return outputPT

def process_pair(tile_path : str, sphere_path : str, coords : str, outputDirectory : str):
    # Import panoramic photo
    srcP = cv2.imread(sphere_path, cv2.IMREAD_COLOR).astype(np.float32)
    # Shrink the panorama resolution
    pW, pH = OUTPUT_WIDTH, int((OUTPUT_WIDTH / srcP.shape[1]) * srcP.shape[0])
    srcPResized = cv2.resize(srcP, (pW, pH), interpolation=cv2.INTER_AREA)
    # Import EXIF GPS Data
    exifP = piexif.load(sphere_path)
    try:
        panoHeading = exifP["GPS"][17][0] / exifP["GPS"][17][1]
    except KeyError:
        print("Skip " + sphere_path + " (no heading data)")
        return 0

    # Import map tile
    srcT = cv2.imread(tile_path, cv2.IMREAD_COLOR).astype(np.float32)
    # Resize the map to match the width with photo
    tW, tH = OUTPUT_WIDTH, int((OUTPUT_WIDTH / srcT.shape[1]) * srcT.shape[0])
    srcTResized = cv2.resize(srcT, (tW, tH), interpolation=cv2.INTER_AREA)


    polarT = cartesian_to_polar(srcTResized, pH, pW)
    polarT_aligned = align_map(polarT, panoHeading)


    # Output polar map and rotated sphere separately
    os.makedirs("output/" + outputDirectory + "/" + str(pathNum), exist_ok=True)
    cv2.imwrite("output/" + outputDirectory + "/" + str(pathNum) + "/map.png", polarT_aligned.astype(np.uint8))
    cv2.imwrite("output/" + outputDirectory + "/" + str(pathNum) + "/sphere.jpg", srcPResized.astype(np.uint8))
    with open("output/" + outputDirectory + "/" + str(pathNum) + "/coords.txt", "w") as coordFile:
        coordFile.write(coords)
    return 1




buildings = os.listdir("input")
allLocations = []
trainingLocations = []
testingLocations = []
for b in buildings:
    bLocations = os.listdir(f"input/{b}")
    for bl in bLocations:
        if bl.find(".txt") != -1:
            bLocations.remove(bl)
            continue
        if (len(os.listdir(f"input/{b}/{bl}")) > 1):
            allLocations.append(f"input/{b}/{bl}")
trainingLocations = random.sample(allLocations, int(len(allLocations) * 0.8))
testingLocations = set.difference(set(allLocations), set(trainingLocations))

for trL in trainingLocations:
    spheres = os.listdir(trL)
    spheres.remove("tile.png")
    tilePath = f"{trL}/tile.png"
    building_name = trL.split("/")[1]
    with open(f"input/{building_name}/{building_name}.txt", "r") as coordFile:
        coords = coordFile.readlines()
    coords = coords[int(trL.split("/")[2]) - 1]
    for sp in spheres:
        pathNum += process_pair(tilePath, f"{trL}/{sp}", f"{building_name}, {coords}", "trainingDataset")
    print("Location: " + trL + ", " + str(len(spheres)) + " processed.")


pathNum = 1
for teL in testingLocations:
    spheres = os.listdir(teL)
    spheres.remove("tile.png")
    tilePath = f"{teL}/tile.png"
    building_name = teL.split("/")[1]
    with open(f"input/{building_name}/{building_name}.txt", "r") as coordFile:
        coords = coordFile.readlines()
    coords = coords[int(teL.split("/")[2]) - 1]
    for sp in spheres:
        pathNum += process_pair(tilePath, f"{teL}/{sp}", f"{building_name}, {coords}", "testingDataset")
    print("Location: " + teL + ", " + str(len(spheres)) + " processed.")


