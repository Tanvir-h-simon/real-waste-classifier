from pathlib import Path

import torch
import torch.nn as nn
import gradio as gr
from torchvision import models, transforms

CLASS_NAMES = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

MODEL_PATH = Path(__file__).parent / "models" / "resnet18_best.pth"

# Rebuild the same ResNet18 shape as in training, then load our trained weights
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Same preprocessing as validation/test in the notebook
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet R, G, B mean and std, same as training
])

def predict(image):
    if image is None:
        return {}
    x = preprocess(image.convert("RGB")).unsqueeze(0)   # add a batch dimension
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return {name: float(p) for name, p in zip(CLASS_NAMES, probs)}

EXAMPLES_DIR = Path(__file__).parent / "examples"
examples = [[str(p)] for p in sorted(EXAMPLES_DIR.glob("*.jpg"))]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Waste photo"),
    outputs=gr.Label(num_top_classes=3, label="Top 3 predictions"),
    title="RealWaste Classifier",
    description=(
        "Upload a photo of a waste item. A fine-tuned ResNet18 predicts its material class out of 9: "
        + ", ".join(CLASS_NAMES) + "."
    ),
    article="Test accuracy 89.8%, macro F1 0.904 on the RealWaste dataset (713 test images).",
    examples=examples,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
