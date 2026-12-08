import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import argparse, csv
import numpy as np, torch, timm
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from sklearn.metrics import accuracy_score, f1_score
from medmnist import DermaMNIST
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--limit", type=int, default=300)   # number of test images to attack
p.add_argument("--bs", type=int, default=32)
p.add_argument("--pgd_steps", type=int, default=10)
p.add_argument("--tag", default="")
a = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
ARCHS = {"ResNet50 (CNN)": "resnet50", "Swin-Tiny (ViT)": "swin_tiny_patch4_window7_224"}
EPS = [0, 1/255, 2/255, 4/255]

class Norm(nn.Module):
    """Normalization lives INSIDE the model, so attacks work on raw pixels in [0,1]."""
    def __init__(self):
        super().__init__()
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x): return (x - self.m) / self.s

def load(arch):
    net = timm.create_model(arch, pretrained=False, num_classes=7)
    net.load_state_dict(torch.load(f"checkpoints/{arch}{a.tag}.pt", map_location="cpu"))
    m = nn.Sequential(Norm(), net).to(device).eval()
    for q in m.parameters(): q.requires_grad_(False)
    return m

loss_fn = nn.CrossEntropyLoss()

def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    g = torch.autograd.grad(loss_fn(model(x), y), x)[0]
    return (x + eps * g.sign()).clamp(0, 1).detach()

def pgd(model, x, y, eps, steps):
    alpha = eps / 4
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa = xa.clone().requires_grad_(True)
        g = torch.autograd.grad(loss_fn(model(xa), y), xa)[0]
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()

tf = T.Compose([T.Resize(224), T.ToTensor()])
ds = Subset(DermaMNIST(split="test", download=True, size=64, transform=tf), range(a.limit))
dl = DataLoader(ds, batch_size=a.bs, num_workers=0)

def run(model, attack, eps):
    preds, ys = [], []
    for x, y in dl:
        x, y = x.to(device), y.squeeze(1).long().to(device)
        if eps > 0:
            x = fgsm(model, x, y, eps) if attack == "FGSM" else pgd(model, x, y, eps, a.pgd_steps)
        with torch.no_grad():
            preds.append(model(x).argmax(1).cpu()); ys.append(y.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return accuracy_score(ys, preds), f1_score(ys, preds, average="macro")

rows = []
models = {}
for name, arch in ARCHS.items():
    models[name] = load(arch)
    for attack in ["FGSM", "PGD"]:
        for eps in EPS:
            acc, f1 = run(models[name], attack, eps)
            rows.append([name, attack, round(eps * 255), acc, f1])
            print(f"{name:18s} {attack:5s} eps={round(eps*255)}/255  acc={acc:.3f}  macroF1={f1:.3f}", flush=True)

with open("attack_results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "attack", "eps_x255", "accuracy", "macro_f1"]); w.writerows(rows)

# Plot: accuracy and macro-F1 vs attack strength
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for k, (ax, title) in enumerate(zip(axs, ["Accuracy", "Macro-F1"])):
    for name in ARCHS:
        for attack, ls in [("FGSM", "--"), ("PGD", "-")]:
            r = [x for x in rows if x[0] == name and x[1] == attack]
            ax.plot([x[2] for x in r], [x[3 + k] for x in r], ls, marker="o", label=f"{name} {attack}")
    ax.set_xlabel("attack strength (eps / 255)"); ax.set_ylabel(title); ax.set_title(title + " under attack"); ax.grid(alpha=.3)
axs[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("attack_curves.png", dpi=150)

# Example figure: one image, clean vs attacked, for both models
tf_x, tf_y = None, None
for i in range(min(60, a.limit)):
    x, y = ds[i]
    x1, y1 = x.unsqueeze(0).to(device), torch.tensor([int(y[0])]).to(device)
    if all(models[n](x1).argmax(1).item() == y1.item() for n in ARCHS):
        tf_x, tf_y = x1, y1; break
if tf_x is None:
    x, y = ds[0]; tf_x, tf_y = x.unsqueeze(0).to(device), torch.tensor([int(y[0])]).to(device)
fig, axs = plt.subplots(2, 3, figsize=(9, 6))
for r, name in enumerate(ARCHS):
    m = models[name]
    adv = pgd(m, tf_x, tf_y, 4/255, a.pgd_steps)
    p0 = m(tf_x).argmax(1).item(); p1 = m(adv).argmax(1).item()
    axs[r, 0].imshow(tf_x[0].cpu().permute(1, 2, 0)); axs[r, 0].set_title(f"{name}\nclean -> {CLASSES[p0]} (true: {CLASSES[tf_y.item()]})", fontsize=8)
    axs[r, 1].imshow(adv[0].cpu().permute(1, 2, 0)); axs[r, 1].set_title(f"attacked (eps=4/255) -> {CLASSES[p1]}", fontsize=8)
    d = (adv - tf_x)[0].cpu().permute(1, 2, 0); axs[r, 2].imshow((d / d.abs().max() + 1) / 2); axs[r, 2].set_title("the change (amplified)", fontsize=8)
    for c in range(3): axs[r, c].axis("off")
plt.tight_layout(); plt.savefig("attack_example.png", dpi=150)
print("Saved attack_results.csv, attack_curves.png, attack_example.png")
