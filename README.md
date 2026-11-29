# multi_branch_perc

Multi-branch driving perception on one shared, frozen DINOv3 encoder. Each branch (objects, road layout = drivable area + lanes, traffic control = lights + signs) will follow the LVMT recipe (query decoder + GRU query memory) and be trained separately.

Workflow: code lives in this repo; Colab only clones / pulls it and runs it.

```bash
# on Colab
git clone https://github.com/mr-intj-22/Multi-Branch-Perc.git || (cd Multi-Branch-Perc && git pull)
```

This README is an append-only log: each step adds a new entry at the bottom, older entries are not edited.

---

## Log

### 2026-11-29 - Step 0: run DINOv3 on a T4 and look at its output

Goal: prove the shared encoder runs on a Colab T4 and see what it produces. No branches yet.

- Added [dinov3_demo.py](dinov3_demo.py): loads a frozen DINOv3 ViT through timm, resizes each image to a multiple of the 16 px patch (default 1280 x 720), runs FP16, times the forward pass, and saves `original | PCA of patch features` (3 PCA components shown as RGB) plus a stats JSON.
- Weights: the official `facebook/dinov3-*` Hugging Face repos are gated (need a login and accepting the license). timm's mirrors (`timm/vit_small_patch16_dinov3.lvd1689m`, `timm/vit_small_plus_patch16_dinov3.lvd1689m`) are not gated, so the script uses those. They are still under Meta's **DINOv3 License**.
- Default model: `vit_small_patch16_dinov3.lvd1689m` (ViT-S/16).
