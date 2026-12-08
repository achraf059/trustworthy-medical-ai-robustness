import torch, timm

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)

# num_classes=7 because HAM10000 has 7 diagnosis types
models = {
    "ResNet50 (CNN)": "resnet50",
    "Swin-Tiny (Vision Transformer)": "swin_tiny_patch4_window7_224",
}

fake_image = torch.randn(1, 3, 224, 224).to(device)  # 1 random 224x224 RGB image

for name, arch in models.items():
    model = timm.create_model(arch, pretrained=True, num_classes=7).to(device)
    model.eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad():
        out = model(fake_image)
    print(f"{name}: {params:.1f}M parameters, output shape {tuple(out.shape)}")
