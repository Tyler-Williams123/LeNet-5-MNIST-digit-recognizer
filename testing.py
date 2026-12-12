import os
import sys

import torch
import ConvNet

base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, "LeNet5.pt")
data_path = os.path.join(base_dir, "data", "MNIST_Test_Preprocessed.pt")

x, y = torch.load(data_path, map_location="cpu")

LeNet5 = ConvNet.convolutionalNetwork()
LeNet5.load_state_dict(torch.load(model_path, map_location="cpu"))
LeNet5.eval()

correct = 0
with torch.no_grad():
    for i in range(0, x.shape[0], 500):
        output = LeNet5(x[i:i + 500])
        correct += (torch.argmax(output, 1) == y[i:i + 500]).sum().item()

print(f"Accuracy: {correct / y.shape[0]:.2%}")
input("Press Enter to exit...")