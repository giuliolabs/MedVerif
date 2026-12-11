import argparse, io, json, random, time
from pathlib import Path
import os
import numpy as np, pandas as pd, torch, timm
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

DATA, MODEL_DIR, RES_DIR = Path(os.environ.get("MEDVERIF_DATA", "data/processed")), Path("models"), Path("results")
ARCH = "mobilenetv2_100"

def random_degrade(img):
    if random.random() < 0.5:
        return img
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

def mask_border(img, frac):
    """Grey out the outer `frac` of the image on all four sides (hides markers/text)."""
    if frac <= 0:
        return img
    a = np.asarray(img).copy(); h, w = a.shape
    mh, mw = int(h * frac), int(w * frac)
    a[:mh, :] = 127; a[-mh:, :] = 127; a[:, :mw] = 127; a[:, -mw:] = 127
    return Image.fromarray(a)

class CXR(Dataset):
    def __init__(self, df, augment=False, mask=0.0):
        self.df, self.augment, self.mask = df.reset_index(drop=True), augment, mask
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(DATA / r.path).convert("L")
        if self.augment:
            img = random_degrade(img)
        img = mask_border(img, self.mask)                 # mask AFTER degradation
        x = (np.asarray(img, np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(x)[None].repeat(3, 1, 1), torch.tensor(r.label, dtype=torch.float32)

@torch.no_grad()
def predict(model, loader, dev, loss_fn):
    model.eval(); ps, ys, tot = [], [], 0.0
    for x, y in loader:
        with torch.autocast("cuda", enabled=dev == "cuda"):
            logit = model(x.to(dev)).squeeze(1)
        tot += loss_fn(logit.float(), y.to(dev)).item() * len(y)
        ps.append(torch.sigmoid(logit).float().cpu()); ys.append(y)
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p, tot / len(y)

def metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)), "acc": float(accuracy_score(y, p > 0.5)),
            "balanced_acc": float(balanced_accuracy_score(y, p > 0.5))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output name, e.g. robust_masked")
    ap.add_argument("--augment", action="store_true", help="random degradation during training")
    ap.add_argument("--mask", type=float, default=0.0, help="border fraction to grey out, e.g. 0.15")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} | {vars(args)}")
    df = pd.read_csv(DATA / "splits.csv")
    mk = lambda s, sh, aug: DataLoader(CXR(df[df.split == s], augment=aug, mask=args.mask),
                                       batch_size=args.bs, shuffle=sh, num_workers=2,
                                       pin_memory=True, persistent_workers=False)
    tr, va, te = mk("train", True, args.augment), mk("val", False, False), mk("test", False, False)

    model = timm.create_model(ARCH, pretrained=True, num_classes=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    MODEL_DIR.mkdir(exist_ok=True); RES_DIR.mkdir(exist_ok=True)
    ckpt = MODEL_DIR / f"{args.name}.pt"
    best = (-1.0, float("inf"))                           # (val AUC, val loss)

    for ep in range(1, args.epochs + 1):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        y, p, vloss = predict(model, va, dev, loss_fn); m = metrics(y, p)
        print(f"Epoch {ep}: train loss {tot/len(tr.dataset):.4f} | val loss {vloss:.4f} | "
              f"val AUC {m['auc']:.4f} | val bal-acc {m['balanced_acc']:.4f} | {time.time()-t0:.0f}s")
        if (m["auc"], -vloss) > (best[0], -best[1]):      # higher AUC, then lower loss
            best = (m["auc"], vloss); torch.save(model.state_dict(), ckpt)
            print(f"  -> saved {ckpt}")

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    y, p, _ = predict(model, te, dev, loss_fn); test = metrics(y, p)
    print("\nTEST:", json.dumps(test, indent=2))
    json.dump({"args": vars(args), "test": test}, open(RES_DIR / f"{args.name}_test.json", "w"), indent=2)

if __name__ == "__main__":
    main()
