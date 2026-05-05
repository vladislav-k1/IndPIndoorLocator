import numpy
import numpy as np
from matplotlib import pyplot as plt

# Plot a graph with losses for every epoch
def singleLineChart(inputPath: str, outputPath: str):
    plt.figure(figsize=(10, 5))
    plt.title("Losses for every epoch in this stage of training")
    plt.xlabel("Epoch")
    plt.ylabel("Average triplet loss")

    epochs = []
    losses = []
    with open(inputPath, "r") as f:
        for line in f:
            pair = line.strip().split(',')
            if len(pair) == 2:
                epochs.append(int(pair[0]))
                losses.append(float(pair[1]))
    plt.plot(epochs, losses, marker='x', linestyle='-', markersize=5)

    # Grid lines
    stages = [21, 41, 61]
    for s in stages:
        plt.axvline(x=s, color='grey', linestyle='--', alpha=0.7)
    plt.grid(True, linestyle='--', alpha=0.4)

    plt.savefig(outputPath)
    print(f"Mean: {numpy.mean(losses)}")
    print(f"Std. dev: {numpy.std(losses)}")

# Plot a graph comparing losses of epochs during 2 training stages
def comparisonChart(firstAttemptPath: str, secondAttemptPath: str, outputPath: str):
    plt.figure(figsize=(10, 5))
    plt.title("Losses for every epoch in different stages of training")
    plt.xlabel("Epoch")
    plt.ylabel("Average triplet loss")


    # First attempt data
    epochsF = []
    lossesF = []
    with open(firstAttemptPath, "r") as f:
        for line in f:
            pair = line.strip().split(',')
            if len(pair) == 2:
                epochsF.append(int(pair[0]))
                lossesF.append(float(pair[1]))
    plot1 = plt.plot(epochsF, lossesF, marker='x', linestyle='-', markersize=5, color='r', label="First attempt")

    # Second attempt data
    epochsS = []
    lossesS = []
    with open(secondAttemptPath, "r") as f:
        for line in f:
            pair = line.strip().split(',')
            if len(pair) == 2:
                epochsS.append(int(pair[0]))
                lossesS.append(float(pair[1]))
    plot2 = plt.plot(epochsS, lossesS, marker='x', linestyle='-', markersize=5, color='b', label="Second attempt")

    # Grid lines
    stages = [21, 41, 61]
    for s in stages:
        plt.axvline(x=s, color='grey', linestyle='--', alpha=0.7)
    plt.grid(True, linestyle='--', alpha=0.4)

    plt.legend([plot1[0], plot2[0]], ['First attempt', 'Second attempt'], loc='upper right')
    plt.savefig(outputPath)
    plt.savefig(outputPath)

# Ranking epochs by versatility
def epochRankChart(inputPath: str, outputPath: str):
    plt.figure(figsize=(10, 5))
    plt.title("Epoch ranking by sum of top-* scores")
    plt.xlabel("Epoch")
    plt.ylabel("Ranking")
    epochs = []
    ranks = []

    with open(inputPath, "r") as f:
        for line in f:
            pair = line.strip().split(',')
            if len(pair) == 4:
                epochs.append(int(pair[0]))
                ranks.append(3 * float(pair[1]) + 2 * float(pair[2]) + float(pair[3]))

    maxRank = np.max(ranks)
    minRank = np.min(ranks)
    rankRange = maxRank - minRank
    for i, r in enumerate(ranks):
        ranks[i] = (r - minRank) / rankRange

    plt.plot(epochs, ranks, marker='x', linestyle='-', markersize=5, color='b', label="Epoch ranking")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.savefig(outputPath)


singleLineChart("models/epochs80/epochLosses.txt", "models/epochs80/lossChart80.svg")
singleLineChart("models/epochs120/epochLosses.txt", "models/epochs120/lossChart120.svg")
comparisonChart(
    "models/epochs80/epochLosses.txt",
    "models/epochs120/epochLosses.txt",
    "models/80_120_comparison_chart.svg")
epochRankChart("models/epochs120/epochTrials.txt", "models/epochs120/epochRanking.svg")


