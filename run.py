import torch
from torchvision import models, transforms
from PIL import Image
import json
import requests

# --- Load Pretrained Model ---
model = models.resnet50(pretrained=True)
model.eval()

# --- Load ImageNet class names ---
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
imagenet_classes = requests.get(url).text.strip().split("\n")

# --- Image Preprocessing ---
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --- Load and transform image ---
image = Image.open("images.jpeg")
img_t = transform(image).unsqueeze(0)

# --- Predict ---
with torch.no_grad():
    outputs = model(img_t)
    probs = torch.nn.functional.softmax(outputs[0], dim=0)
    top5_prob, top5_catid = torch.topk(probs, 5)

# --- Display top 5 predictions ---
print("Top 5 Predictions:")
for i in range(top5_prob.size(0)):
    print(f"{imagenet_classes[top5_catid[i]]}: {top5_prob[i].item()*100:.2f}%")
