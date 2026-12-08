import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # let Mac GPU fall back to CPU for rare unsupported ops
import argparse, time
import numpy as np, torch, timm
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from sklearn.metrics import f1_score, accuracy_score
from medmnist import DermaMNIST

p = argparse.ArgumentParser()
p.add_argument("--model", default="resnet50")  # resnet50 or swin_tiny_patch4_window7_224
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--limit", type=int, default=0)  # >0 = use only this many train images (quick test)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--size", type=int, default=64)  # 28, 64, 128 or 224
p.add_argument("--tag", default="")
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "| Model:", a.model)

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet statistics
train_tf = T.Compose([T.Resize(224), T.RandomHorizontalFlip(), T.RandomRotation(20), T.ToTensor(), norm])
eval_tf = T.Compose([T.Resize(224), T.ToTensor(), norm])

train_ds = DermaMNIST(split="train", download=True, size=a.size, transform=train_tf)
val_ds = DermaMNIST(split="val", download=True, size=a.size, transform=eval_tf)
test_ds = DermaMNIST(split="test", download=True, size=a.size, transform=eval_tf)
if a.limit:
    train_ds = Subset(train_ds, range(a.limit))

# Show class imbalance (this is the lazy-model trap)
labels = test_ds.labels.flatten()
print("Test class counts:", np.bincount(labels, minlength=7))
print(f"Always-guess-majority accuracy: {np.bincount(labels).max()/len(labels):.3f}")

train_dl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=a.size, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=a.size, num_workers=0)

model = timm.create_model(a.model, pretrained=True, num_classes=7).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()

def evaluate(dl):
    model.eval(); preds, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            preds.append(model(x.to(device)).argmax(1).cpu()); ys.append(y.squeeze(1))
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return accuracy_score(ys, preds), f1_score(ys, preds, average="macro")

for ep in range(a.epochs):
    model.train(); t0 = time.time(); total = 0
    for i, (x, y) in enumerate(train_dl):
        x, y = x.to(device), y.squeeze(1).long().to(device)
        loss = loss_fn(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()
        if i % 20 == 0: print(f"  epoch {ep+1} batch {i}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
    acc, f1 = evaluate(val_dl)
    print(f"Epoch {ep+1}: train loss {total/len(train_dl):.3f} | val acc {acc:.3f} | val macro-F1 {f1:.3f} | {time.time()-t0:.0f}s")

acc, f1 = evaluate(test_dl)
print(f"\nTEST RESULT [{a.model}]: accuracy {acc:.3f} | macro-F1 {f1:.3f}")
os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), f"checkpoints/{a.model}{a.tag}.pt")
print("Saved checkpoint.")
