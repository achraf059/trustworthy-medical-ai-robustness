import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import argparse, csv, time
import torch, timm
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from sklearn.metrics import accuracy_score, f1_score
from medmnist import DermaMNIST

p = argparse.ArgumentParser()
p.add_argument("--arch", default="resnet50")   # resnet50 or swin_tiny_patch4_window7_224
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--eps", type=float, default=2)  # training attack strength (x/255)
p.add_argument("--steps", type=int, default=3)  # PGD steps used during training
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--limit_train", type=int, default=0)
p.add_argument("--limit_eval", type=int, default=300)
p.add_argument("--tag", default="")
a = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "| Arch:", a.arch)

class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x): return (x - self.m) / self.s

net = timm.create_model(a.arch, pretrained=False, num_classes=7)
net.load_state_dict(torch.load(f"checkpoints/{a.arch}{a.tag}.pt", map_location="cpu"))
model = nn.Sequential(Norm(), net).to(device)
loss_fn = nn.CrossEntropyLoss()

def pgd(model, x, y, eps, steps):
    alpha = eps / 4
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa = xa.clone().requires_grad_(True)
        g = torch.autograd.grad(loss_fn(model(xa), y), xa)[0]
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()

train_tf = T.Compose([T.Resize(224), T.RandomHorizontalFlip(), T.RandomRotation(20), T.ToTensor()])
eval_tf = T.Compose([T.Resize(224), T.ToTensor()])
train_ds = DermaMNIST(split="train", download=True, size=64, transform=train_tf)
if a.limit_train: train_ds = Subset(train_ds, range(a.limit_train))
test_ds = Subset(DermaMNIST(split="test", download=True, size=64, transform=eval_tf), range(a.limit_eval))
train_dl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=a.bs, num_workers=0)

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
eps_train = a.eps / 255

for ep in range(a.epochs):
    t0, total = time.time(), 0
    for i, (x, y) in enumerate(train_dl):
        x, y = x.to(device), y.squeeze(1).long().to(device)
        model.eval()                       # craft the attack without disturbing batch-norm statistics
        xadv = pgd(model, x, y, eps_train, a.steps)
        model.train()
        loss = loss_fn(model(torch.cat([x, xadv])), torch.cat([y, y]))   # learn from clean + attacked images
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()
        if i % 10 == 0: print(f"  epoch {ep+1} batch {i}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
        if i % 10 == 0:
            import gc; gc.collect()
            if device == "mps": torch.mps.empty_cache()
    print(f"Epoch {ep+1}: loss {total/len(train_dl):.3f} | {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"checkpoints/{a.arch}{a.tag}_adv.pt")

# Re-attack the hardened model with PGD-10 (same test images as before)
model.eval()
rows = []
for e in [0, 1, 2, 4]:
    preds, ys = [], []
    for x, y in test_dl:
        x, y = x.to(device), y.squeeze(1).long().to(device)
        if e > 0: x = pgd(model, x, y, e / 255, 10)
        with torch.no_grad(): preds.append(model(x).argmax(1).cpu())
        ys.append(y.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    acc, f1 = accuracy_score(ys, preds), f1_score(ys, preds, average="macro")
    rows.append([a.arch + "_adv", "PGD", e, acc, f1])
    print(f"HARDENED {a.arch} PGD eps={e}/255  acc={acc:.3f}  macroF1={f1:.3f}", flush=True)

with open(f"adv_results_{a.arch}{a.tag}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "attack", "eps_x255", "accuracy", "macro_f1"]); w.writerows(rows)
print("Saved checkpoint and CSV.")
