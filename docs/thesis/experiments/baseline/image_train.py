"""Baseline (image): fine-tune a pretrained classifier on a folder of class sub-folders, evaluate it on held-out
images and export it to ONNX with its class order and preprocessing, the work one platform run does for images.

Usage: python image_train.py images_dir out_dir [epochs]
"""

import copy
import json
import pathlib
import sys

import numpy as np
import onnxruntime as ort
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def loader(folder, indices, transform, shuffle):
    data = datasets.ImageFolder(folder, transform=transform)
    return DataLoader(Subset(data, indices), batch_size=32, shuffle=shuffle, num_workers=0)


def evaluate(model, data, device):
    model.eval()
    correct, total, loss = 0, 0, 0.0
    with torch.no_grad():
        for x, y in data:
            logits = model(x.to(device))
            loss += nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
            correct += (logits.argmax(1).cpu() == y).sum().item()
            total += len(y)
    return correct / total, loss / total


def main(folder: str, out: str, epochs: str = "5") -> dict:
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = datasets.ImageFolder(folder)
    idx = np.arange(len(base.targets))
    train_idx, rest = train_test_split(idx, test_size=0.3, stratify=base.targets, random_state=0)
    val_idx, test_idx = train_test_split(
        rest, test_size=0.5, stratify=[base.targets[i] for i in rest], random_state=0
    )
    plain = transforms.Compose(
        [transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    augmented = transforms.Compose([transforms.RandomHorizontalFlip(), plain])
    train = loader(folder, train_idx, augmented, True)
    val = loader(folder, val_idx, plain, False)
    test = loader(folder, test_idx, plain, False)
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(base.classes))
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    best, best_loss = None, float("inf")
    for epoch in range(int(epochs)):
        model.train()
        for x, y in train:
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            optimiser.step()
        accuracy, loss = evaluate(model, val, device)
        print(f"epoch {epoch + 1}: validation accuracy {accuracy:.3f}, loss {loss:.4f}")
        if loss < best_loss:
            best, best_loss = copy.deepcopy(model.state_dict()), loss
    model.load_state_dict(best)
    test_accuracy, _ = evaluate(model, test, device)
    model.cpu().eval()
    torch.onnx.export(
        model,
        (torch.zeros(2, 3, SIZE, SIZE),),
        str(out_dir / "model.onnx"),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    manifest = {"classes": base.classes, "size": SIZE, "resize": "shorter_edge_center_crop", "mean": MEAN, "std": STD}
    (out_dir / "model.json").write_text(json.dumps(manifest, indent=2))
    session = ort.InferenceSession(str(out_dir / "model.onnx"))
    agree = total = 0
    with torch.no_grad():
        for x, _ in test:
            onnx_top = session.run(None, {"image": x.numpy()})[0].argmax(1)
            agree += int((onnx_top == model(x).argmax(1).numpy()).sum())
            total += len(x)
    return {"testAccuracy": test_accuracy, "onnxAgreesWithModel": agree / total}


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:4])))
