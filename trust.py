import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import argparse, csv
import numpy as np, torch, timm
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from medmnist import DermaMNIST
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--limit", type=int, default=2005)     # images used for calibration
p.add_argument("--n_attack", type=int, default=200)   # images used for attack / center-focus stats
p.add_argument("--tag", default="")
a = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SWIN = "swin_tiny_patch4_window7_224"
MODELS = {
    "ResNet50": ("resnet50", f"checkpoints/resnet50{a.tag}.pt"),
    "ResNet50 hardened": ("resnet50", f"checkpoints/resnet50{a.tag}_adv.pt"),
    "Swin": (SWIN, f"checkpoints/{SWIN}{a.tag}.pt"),
    "Swin hardened": (SWIN, f"checkpoints/{SWIN}{a.tag}_adv.pt"),
}

class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x): return (x - self.m) / self.s

def load(arch, path):
    net = timm.create_model(arch, pretrained=False, num_classes=7)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    layer = net.layer4[-1] if arch == "resnet50" else net.layers[-1].blocks[-1]
    return nn.Sequential(Norm(), net).to(device).eval(), layer

def gradcam(model, layer, x):
    """Returns heatmaps (B,224,224) in [0,1], logits."""
    acts, grads = [], []
    def fwd(m, i, o):
        acts.append(o)
        o.register_hook(lambda g: grads.append(g))
    h = layer.register_forward_hook(fwd)
    model.zero_grad()
    logits = model(x)
    cls = logits.argmax(1)
    logits.gather(1, cls[:, None]).sum().backward()
    h.remove()
    act, grad = acts[0], grads[0]
    if act.dim() == 4 and act.shape[1] == act.shape[2] and act.shape[3] != act.shape[1]:
        act, grad = act.permute(0, 3, 1, 2), grad.permute(0, 3, 1, 2)   # Swin gives (B,H,W,C)
    w = grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=224, mode="bilinear", align_corners=False)[:, 0]
    mn = cam.flatten(1).min(1)[0].view(-1, 1, 1); mx = cam.flatten(1).max(1)[0].view(-1, 1, 1)
    return ((cam - mn) / (mx - mn + 1e-8)).detach().cpu(), logits.detach()

loss_fn = nn.CrossEntropyLoss()
def pgd(model, x, y, eps, steps=10):
    alpha = eps / 4
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa = xa.clone().requires_grad_(True)
        g = torch.autograd.grad(loss_fn(model(xa), y), xa)[0]
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()

def ece(conf, correct, bins=10):
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total

tf = T.Compose([T.Resize(224), T.ToTensor()])
full = DermaMNIST(split="test", download=True, size=64, transform=tf)
labels_all = full.labels.flatten()
cal_dl = DataLoader(Subset(full, range(min(a.limit, len(full)))), batch_size=64, num_workers=0)
att_ds = Subset(full, range(a.n_attack))
att_dl = DataLoader(att_ds, batch_size=32, num_workers=0)

# images for the picture grid: first test image of each of these classes
show_idx = [int(np.where(labels_all == c)[0][0]) for c in [4, 5, 1, 2]]   # mel, nv, bcc, bkl
show_x = torch.stack([full[i][0] for i in show_idx]).to(device)

models, rows, grid_cams, grid_pred = {}, [], {}, {}
for name, (arch, path) in MODELS.items():
    model, layer = load(arch, path); models[name] = (model, layer)
    print(f"\n=== {name} ===", flush=True)

    # 1) calibration on clean images
    confs, corr = [], []
    with torch.no_grad():
        for x, y in cal_dl:
            pr = F.softmax(model(x.to(device)), 1).cpu()
            c, k = pr.max(1)
            confs.append(c); corr.append(k == y.squeeze(1))
    confs, corr = torch.cat(confs).numpy(), torch.cat(corr).numpy().astype(float)
    e = ece(confs, corr)
    print(f"clean: accuracy {corr.mean():.3f} | mean confidence {confs.mean():.3f} | ECE {e:.3f}", flush=True)

    # 2) confidently wrong under attack + center focus (subset)
    wrong_conf_clean, wrong_conf_att, acc_att, center = [], [], [], []
    for x, y in att_dl:
        x, y = x.to(device), y.squeeze(1).long().to(device)
        cam, logits = gradcam(model, layer, x)
        center.append((cam[:, 56:168, 56:168].sum((1, 2)) / (cam.sum((1, 2)) + 1e-8)).numpy())
        with torch.no_grad():
            pc, kc = F.softmax(logits, 1).max(1)
        wrong_conf_clean += pc[kc != y].cpu().tolist()
        xa = pgd(model, x, y, 2 / 255)
        with torch.no_grad():
            pa, ka = F.softmax(model(xa), 1).max(1)
        wrong_conf_att += pa[ka != y].cpu().tolist(); acc_att.append((ka == y).float().cpu())
    center = np.concatenate(center); acc_att = torch.cat(acc_att).mean().item()
    wc = np.mean(wrong_conf_clean) if wrong_conf_clean else float("nan")
    wa = np.mean(wrong_conf_att) if wrong_conf_att else float("nan")
    print(f"mean confidence when WRONG: clean {wc:.3f} | under PGD 2/255 {wa:.3f} (attacked acc {acc_att:.3f})")
    print(f"center focus of heatmap (share of heat in middle 50%x50%): {center.mean():.3f}", flush=True)
    rows.append([name, corr.mean(), confs.mean(), e, wc, wa, acc_att, center.mean()])

    # 3) heatmaps for the picture grid
    cam, logits = gradcam(model, layer, show_x)
    pr = F.softmax(logits, 1).cpu()
    grid_cams[name] = cam.numpy(); grid_pred[name] = [(CLASSES[k], c) for c, k in zip(*pr.max(1))]

with open("trust_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "accuracy", "mean_conf", "ECE", "conf_when_wrong_clean", "conf_when_wrong_PGD2", "acc_PGD2", "center_focus"])
    w.writerows(rows)

# Figure 1: heatmaps on clean images
names = list(MODELS)
fig, axs = plt.subplots(len(show_idx), 5, figsize=(13, 2.7 * len(show_idx)))
for r, i in enumerate(show_idx):
    img = show_x[r].cpu().permute(1, 2, 0).numpy()
    axs[r, 0].imshow(img); axs[r, 0].set_title(f"original (true: {CLASSES[int(labels_all[i])]})", fontsize=8)
    for c, n in enumerate(names):
        axs[r, c + 1].imshow(img); axs[r, c + 1].imshow(grid_cams[n][r], cmap="jet", alpha=0.5)
        lab, conf = grid_pred[n][r]
        axs[r, c + 1].set_title(f"{n}\n-> {lab} ({conf:.2f})", fontsize=8)
    for c in range(5): axs[r, c].axis("off")
plt.tight_layout(); plt.savefig("gradcam_clean.png", dpi=150)

# Figure 2: one image, clean vs PGD 2/255 attacked, all four models
x1 = show_x[:1]; y1 = torch.tensor([int(labels_all[show_idx[0]])]).to(device)
fig, axs = plt.subplots(len(names), 4, figsize=(10, 2.6 * len(names)))
for r, n in enumerate(names):
    model, layer = models[n]
    xa = pgd(model, x1, y1, 2 / 255)
    for c, (xx, tag) in enumerate([(x1, "clean"), (xa, "attacked 2/255")]):
        cam, lg = gradcam(model, layer, xx)
        pr = F.softmax(lg, 1).cpu(); conf, k = pr.max(1)
        img = xx[0].detach().cpu().permute(1, 2, 0).numpy()
        axs[r, 2 * c].imshow(img); axs[r, 2 * c].set_title(f"{n} | {tag}\n-> {CLASSES[k.item()]} ({conf.item():.2f})", fontsize=8)
        axs[r, 2 * c + 1].imshow(img); axs[r, 2 * c + 1].imshow(cam[0].numpy(), cmap="jet", alpha=0.5)
        axs[r, 2 * c + 1].set_title("where it looks", fontsize=8)
        for q in (2 * c, 2 * c + 1): axs[r, q].axis("off")
plt.tight_layout(); plt.savefig("gradcam_attack.png", dpi=150)
print("\nSaved trust_results.csv, gradcam_clean.png, gradcam_attack.png")
