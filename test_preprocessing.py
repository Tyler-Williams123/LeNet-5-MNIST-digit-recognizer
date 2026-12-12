import torch
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([transforms.Pad(2), transforms.ToTensor()])
dataset = torchvision.datasets.MNIST("data", train=False, transform=transform, download=True)

x = torch.stack([img for img, _ in dataset])
y = torch.tensor(dataset.targets)
torch.save((x, y), "data/MNIST_Test_Preprocessed.pt")