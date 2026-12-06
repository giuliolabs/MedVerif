import io, random
from PIL import ImageFilter
import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

DATA = Path("data/processed")
MODEL_DIR, RES_DIR = Path("models"), Path("results")
ARCH, EPOCHS, BS, LR, SEED = "mobilenetv2_100", 8, 32, 3e-4, 42

def random_degrade(img):
    if random.random() < 0.5:
        return img                                        # keep half the images clean
    op = random.choice(["jpeg", "resize", "blur", "noise"])
    if op == "jpeg":
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=random.randint(40, 95)); buf.seek(0)
        return Image.open(buf).convert("L")
    if op == "resize":
        f = random.uniform(0.25, 0.9); w, h = img.size
        return img.resize((int(w*f), int(h*f)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if op == "blur":
        return img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
    a = np.asarray(img, np.float32) + np.random.normal(0, random.uniform(1, 8), (img.size[1], img.size[0]))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

class CXR(Dataset):
    def __init__(self, df, augment=False):
        self.df, self.augment = df.reset_index(drop=True), augment
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(DATA / r.path).convert("L")
        if self.augment:
            img = random_degrade(img)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        x = torch.from_numpy(x)[None].repeat(3, 1, 1)
        return x, torch.tensor(r.label, dtype=torch.float32)

@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", enabled=dev == "cuda"):
            ps.append(torch.sigmoid(model(x.to(dev)).squeeze(1)).float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)),
            "acc": float(accuracy_score(y, p > 0.5)),
            "balanced_acc": float(balanced_accuracy_score(y, p > 0.5))}

def main():
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", dev)
    df = pd.read_csv(DATA / "splits.csv")
    mk = lambda s, sh, aug=False: DataLoader(CXR(df[df.split == s], augment=aug), batch_size=BS,
                                             shuffle=sh, num_workers=2, persistent_workers=False)
    tr, va, te = mk("train", True, aug=True), mk("val", False), mk("test", False)

    model = timm.create_model(ARCH, pretrained=True, num_classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    MODEL_DIR.mkdir(exist_ok=True); RES_DIR.mkdir(exist_ok=True)
    best = -1

    for ep in range(1, EPOCHS + 1):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        m = metrics(*predict(model, va, dev))
        print(f"Epoch {ep}: loss {tot/len(tr.dataset):.4f} | val AUC {m['auc']:.4f} "
              f"| val bal-acc {m['balanced_acc']:.4f} | {time.time()-t0:.0f}s")
        if m["auc"] > best:
            best = m["auc"]; torch.save(model.state_dict(), MODEL_DIR / "baseline.pt")

    model.load_state_dict(torch.load(MODEL_DIR / "baseline.pt"))
    test = metrics(*predict(model, te, dev))
    print("\nTEST:", json.dumps(test, indent=2))
    json.dump({"arch": ARCH, "epochs": EPOCHS, "test": test},
              open(RES_DIR / "baseline_test.json", "w"), indent=2)

if __name__ == "__main__":   # required on Windows when num_workers > 0
    main()
