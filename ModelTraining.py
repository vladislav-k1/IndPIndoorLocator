import os
import time
import torch
from torchvision.transforms import transforms
from MapSphereDataset import MapSphereDataSet
import c2de_model

LAST_SAVED_EPOCH = 0

class TrainingOptions:
    def __init__(self):
        self.isTrain = True
        self.input_c = 3
        self.r_model = "SAFA"
        self.polar = True
        self.gpu_ids = [0] if torch.cuda.is_available() else []
        self.sa_num = 8
        self.channel_num = 256
        self.checkpoints_dir = "./checkpoints"
        self.name = "indoorLocator"
        self.preprocess = "none"
        self.seed = 2026

        # Optimiser parameters
        self.lr_r = 0.0001
        self.b1 = 0.5
        self.b2 = 0.999
        self.batch_size = 16

        # Loss function parameters
        self.lambda_sm = 10
        self.hard_topk_ratio = 1.0
        self.hard_decay1_topk_ratio = 0.1
        self.hard_decay2_topk_ratio = 0.05
        self.hard_decay3_topk_ratio = 0.01

# Resize input images to 512x256 -> convert them to tensors -> normalise their pixel values
data_transforms = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
# Initialise PyTorch training dataset with 80% of map tile - spherical image pairs.
training_dataset = MapSphereDataSet("trainingDataset", data_transforms)

train_loader = torch.utils.data.DataLoader(training_dataset, batch_size=16, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

opt = TrainingOptions()
model = c2de_model.cd2eFinalModel(opt)

num_epochs = 80 # Number of epochs to train

# Training can be resumed from LAST_SAVED_EPOCH during previous executions
if LAST_SAVED_EPOCH > 0:
    weightsModel = f"models/location_model_epoch_{LAST_SAVED_EPOCH}.pth"
    model.netR.load_state_dict(torch.load(weightsModel))
    start_epoch = LAST_SAVED_EPOCH + 1
else:
    start_epoch = 0

# Model training process
print("Training status: START!")
start_time = time.time()
os.makedirs("models")
for epoch in range(start_epoch, num_epochs):
    sum_of_epoch_losses = 0
    print(f"\nEpoch N {str(epoch)}")
    for b, batch in enumerate(train_loader):
        model.set_input(batch)
        model.optimize_parameters(epoch)
        sum_of_epoch_losses += model.loss_r.item()
        if b % 10 == 0:
            print(f"Batch {b}/{len(train_loader) - 1}: Loss {model.loss_r.item()}")
    torch.save(model.netR.state_dict(), f"models/location_model_epoch_{str(epoch)}.pth")
    print(f"Epoch {str(epoch)} saved!")
    average_epoch_loss = sum_of_epoch_losses / len(train_loader)
    with open(f"models/epochLosses.txt", "a") as els:
        els.write(f"{epoch}, {average_epoch_loss}\n")
    print(f"Average epoch {epoch} loss: {average_epoch_loss}")
end_time = time.time()
print("Training status: END!")
print(f"Time taken to complete the training: {str(end_time - start_time)}")



