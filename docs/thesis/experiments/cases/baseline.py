"""Hand-written reference models for the case studies, trained on the same splits the platform got.

Each is what a programmer who knows the usual library would write in an afternoon: no tuning beyond the library's
defaults, the validation split used only where the method needs it (picking the best epoch for the image model).
They are a reference point for the platform's scores, not a state-of-the-art result.

    python baseline.py <bank|beans|vsfc> <data dir> <out.json>

  bank   one-hot encoding of the text columns + HistGradientBoostingClassifier (scikit-learn defaults)
  vsfc   TF-IDF over words and word pairs + LogisticRegression (scikit-learn defaults, max_iter 1000)
  beans  ResNet-50 pretrained on ImageNet, new head, AdamW 1e-4, 10 epochs, shorter edge to 224 then centre crop,
         horizontal flip; the epoch with the lowest validation loss is kept
"""

import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def bank(data: str) -> list[dict]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    train, test = (pd.read_csv(os.path.join(data, "bank", f"{s}.csv")) for s in ("train", "test"))
    x = pd.get_dummies(pd.concat([train, test]).drop(columns=["y"]), dtype=float)
    x_train, x_test = x.iloc[: len(train)], x.iloc[len(train) :]
    model = HistGradientBoostingClassifier(random_state=0).fit(x_train, train["y"])
    return [{"label": a, "prediction": b} for a, b in zip(test["y"], model.predict(x_test))]


def vsfc(data: str) -> list[dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train, test = (pd.read_csv(os.path.join(data, "vsfc", f"{s}.csv"), keep_default_na=False) for s in ("train", "test"))
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    model.fit(train["sentence"], train["sentiment"])
    return [{"label": a, "prediction": b} for a, b in zip(test["sentiment"], model.predict(test["sentence"]))]


def beans(data: str) -> list[dict]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms

    torch.manual_seed(0)
    size, mean, std = 224, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    plain = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor(), transforms.Normalize(mean, std)])
    augmented = transforms.Compose([transforms.RandomHorizontalFlip(), plain])
    root = os.path.join(data, "beans")
    sets = {s: datasets.ImageFolder(os.path.join(root, s), transform=augmented if s == "train" else plain) for s in ("train", "validation", "test")}
    loaders = {s: DataLoader(d, batch_size=16, shuffle=s == "train", num_workers=0) for s, d in sets.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(sets["train"].classes))
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def scores(loader):
        model.eval()
        out, loss = [], 0.0
        with torch.no_grad():
            for x, y in loader:
                logits = model(x.to(device))
                loss += nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
                out += logits.argmax(1).cpu().tolist()
        return out, loss / len(loader.dataset)

    best, best_loss = None, float("inf")
    for epoch in range(10):
        model.train()
        for x, y in loaders["train"]:
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            optimiser.step()
        _, loss = scores(loaders["validation"])
        print(f"epoch {epoch + 1}: validation loss {loss:.4f}", flush=True)
        if loss < best_loss:
            best, best_loss = copy.deepcopy(model.state_dict()), loss
    model.load_state_dict(best)
    predicted, _ = scores(loaders["test"])
    names = sets["test"].classes
    return [{"label": names[y], "prediction": names[p]} for (_, y), p in zip(sets["test"].samples, predicted)]


if __name__ == "__main__":
    case, data, out = sys.argv[1:4]
    started = time.perf_counter()
    rows = {"bank": bank, "vsfc": vsfc, "beans": beans}[case](data)
    seconds = time.perf_counter() - started
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "seconds": seconds}, f)
    accuracy = float(np.mean([r["label"] == r["prediction"] for r in rows]))
    print(f"{case}: {len(rows)} test items, accuracy {accuracy:.4f}, {seconds:.0f} s")
