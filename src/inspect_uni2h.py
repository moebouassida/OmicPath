import torch
from huggingface_hub import hf_hub_download
import os

model_path = hf_hub_download(
    repo_id="MahmoodLab/UNI2-h",
    filename="pytorch_model.bin",
    repo_type="model",
)

ckpt = torch.load(model_path, map_location="cpu", weights_only=False)

# Key shapes to infer architecture
print("cls_token     :", ckpt["cls_token"].shape)
print("pos_embed     :", ckpt["pos_embed"].shape)
print("patch_embed   :", ckpt["patch_embed.proj.weight"].shape)
print("mlp fc1 w     :", ckpt["blocks.0.mlp.fc1.weight"].shape)
print("mlp fc2 w     :", ckpt["blocks.0.mlp.fc2.weight"].shape)
print("attn qkv w    :", ckpt["blocks.0.attn.qkv.weight"].shape)

# Count blocks
n_blocks = sum(
    1 for k in ckpt if k.startswith("blocks.") and k.endswith(".norm1.weight")
)
print("n_blocks      :", n_blocks)

# reg_token
if "reg_token" in ckpt:
    print("reg_token     :", ckpt["reg_token"].shape)
