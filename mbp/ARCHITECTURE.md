# Model architecture (`mbp/`)

The package is plain PyTorch + Python, with no detection frameworks.

The design has one shared, frozen DINOv3 encoder and separately trained task branches. This file describes the encoder, the ViT-Adapter and the objects branch (instance segmentation, `mbp/instance`). Shapes are given for the 640 x 640 training input.

```mermaid
flowchart TD
    I["Image 640x640 RGB uint8"] --> P["preprocess: ImageNet mean/std, FP16"]
    P --> E["DINOv3 ViT-S/16 (FROZEN)<br/>12 blocks, dim 384, 40x40 = 1600 patch tokens + CLS + 4 registers"]
    E -- "taps after blocks 3 / 6 / 9 / 12<br/>4 x (B, 384, 40, 40)" --> A
    P --> SP["Spatial prior CNN (trainable)<br/>stem s4 / c2 s8 / c3 s16 / c4 s32"]
    SP --> A["ViT-Adapter (trainable)<br/>4 interaction blocks: injector + extractor<br/>(multi-scale deformable attention)"]
    A -- "p3 (384, 80x80) s8" --> PD
    A -- "p4 (384, 40x40) s16" --> PD
    A -- "p5 (384, 20x20) s32" --> PD
    SP -- "stem (64, 160x160) s4" --> PD
    PD["Pixel decoder (FPN top-down)<br/>p5 -> p4 -> p3 -> stem"] -- "mask features (256, 160x160) s4" --> D
    PD -- "memory: y4 (40x40), y3 (80x80)" --> D
    D["Masked query decoder<br/>9 layers, d 256, 150 queries (+150 o2m in training)"] --> O["per layer: class logits (150, 7) + mask logits (150, 160x160)"]
    O --> INF["NMS-free inference: top-100 (query, class),<br/>score = class prob x mask quality"]
```

| Part | Trainable | Params | Code |
|---|---|---|---|
| DINOv3 ViT-S/16 encoder | no (frozen, FP16) | 21.59 M | `encoder/dinov3_vit.py`, `encoder/shared.py` |
| ViT-Adapter (spatial prior + 4 interaction blocks) | yes | 8.94 M | `adapter/vit_adapter.py` |
| Pixel decoder + masked query decoder | yes | 12.58 M | `instance/model.py` |
| **Total trainable** | | **21.52 M** | |

## 1. Shared encoder: DINOv3 ViT-S/16 (frozen)

- **Model:** a pure-PyTorch reimplementation of timm's `vit_small_patch16_dinov3`. It loads the `timm/vit_small_patch16_dinov3.lvd1689m` safetensors directly, and its outputs are bit-identical to timm (Step 1).
- **Shape:** patch 16, dim 384, 12 blocks, 6 heads, GELU MLP 1536, 2D RoPE, CLS + 4 register tokens.
- **Output:** `SharedEncoder` returns the tokens after blocks 3/6/9/12, LayerNorm-ed, without the prefix tokens, reshaped to maps `(B, 384, H/16, W/16)`.
- **Frozen:** it always stays in eval mode with no gradients, runs in FP16, and is shared by every branch.

## 2. ViT-Adapter (trainable, `adapter/vit_adapter.py`)

This adds the fine spatial detail that a stride-16 ViT lacks (after Chen et al., ViT-Adapter, ICLR 2023). The frozen ViT is not modified; the adapter reads its four taps.

- **Spatial prior:** a small CNN on the image (conv-BN-ReLU). It produces a stem at stride 4 (64 ch) and maps c2/c3/c4 at strides 8/16/32, each projected to 384 ch with GroupNorm.
- **Interaction blocks:** there is one block per ViT tap, 4 in total.
  - **Injector:** the ViT tap tokens query the 3 spatial maps through multi-scale deformable attention (6 heads, 4 points per level) and add the result, scaled by a learned gate initialised at 0.1.
  - **Extractor:** the spatial tokens (all 3 scales) query the injected ViT map through deformable attention, followed by an FFN.
  - **Implementation:** deformable attention is written with `grid_sample`, so there is no custom CUDA op.
- **Outputs (GroupNorm):**
  - `p3 = c2' + up(T)`, stride 8, 80x80
  - `p4 = c3' + T`, stride 16, 40x40
  - `p5 = c4' + down(T)`, stride 32, 20x20
- The stem (stride 4) is also read by the instance branch, through a forward hook.

## 3. Instance segmentation branch (`instance/`)

### 3.1 Pixel decoder (`model.PixelDecoder`)

- **Top-down FPN:** 1x1 lateral convs to 256 ch, then upsampling, addition and a 3x3 conv-GN-GELU at each step: `p5 -> p4 -> p3 -> stem (s4)`.
- **Mask features:** a 1x1 projection of the stride-4 level, `(B, 256, 160, 160)`.
- **Decoder memory:** the two FPN levels `y4` (40x40, coarse) and `y3` (80x80, fine). p5 only feeds the top-down path. This follows the YOLO27 "fine + coarse, no intermediate" idea; here p4 is the native ViT resolution.

### 3.2 Masked query decoder (`model.MaskedDecoder`)

- **Queries:** 150 one-to-one (o2o) queries, each with a learned content embedding and a learned positional embedding.
- **Layers:** 9 layers in Mask2Former order, post-norm:
  1. masked cross-attention to the memory
  2. self-attention between queries
  3. FFN (256 -> 1024 -> 256)
- **Settings:** d 256, 8 heads, attention on `F.scaled_dot_product_attention`.
- **Scales:** round-robin over the 2 memory levels (layer i uses `y4` when i is even, `y3` when odd). Each memory gets a sine positional encoding plus a learned level embedding.
- **Masked attention:** each query attends only where its previous prediction's mask, resized to that memory level, is ≥ 0.5. If that mask is empty, it attends everywhere.
- **Prediction head:** shared by all layers. After a LayerNorm:
  - class: a linear layer to 6 classes + "no object"
  - mask: a 3-layer MLP embedding, dot product with the stride-4 mask features, giving `(150, 160, 160)` mask logits
- **Outputs:** the head runs on the initial queries and after every layer, giving 10 predictions in total. All 10 are supervised (deep supervision).
- **One-to-many (o2m) group, training only:** 150 extra queries share all weights. Self-attention between the o2o and o2m groups is blocked, so the o2o group behaves exactly as at inference. The group is dropped at inference.

### 3.3 Training losses (`criterion.SetCriterion`)

- **Matching:** Hungarian (one-to-one), per image and per decoder output.
  - Cost = `2 * (-class prob) + 5 * point BCE + 5 * point Dice`.
  - It is computed on 4096 random points, against the full-resolution (640 px) ground-truth masks.
- **Loss per output:** `2 * CE + 5 * BCE + 5 * Dice`.
  - CE uses "no object" weight 0.1.
  - BCE and Dice use 4096 importance-sampled points per matched mask: 75% at the most uncertain locations among 3x oversampled candidates, 25% random. They are compared to full-resolution ground truth, so small objects are never lost to grid downsampling.
- **Small-object weight (YOLO26 STAL idea):** matched instances are weighted `min(2, (4096 / area_px) ** 0.25)` on their class and mask losses. The weight is 1 for objects of 64x64 px or larger, rising to 2 for objects of 16x16 px or smaller.
- **Hybrid o2m loss (YOLO27 "foreground alignment", H-DETR):** the o2m group is matched to the ground truth repeated k = 4 times, so up to 4 queries learn each object. It speeds up learning without adding duplicates to the o2o output.
- **Progressive weighting (YOLO26 ProgLoss idea):** total loss = Σ over 10 outputs of (o2o loss + w(t) · o2m loss), where `w(t) = 1 - 0.75 * t / T` falls from 1.0 to 0.25 over training.

### 3.4 Inference (`model.instance_inference`)

The method is Mask2Former's, with no NMS:
1. Take the final-layer outputs and the softmax over the 6 classes.
2. Keep the top-100 (query, class) pairs.
3. Upsample each mask to the input size and threshold the logits at 0.
4. Score = class prob × mean mask probability inside the mask.

### 3.5 Data and evaluation

- **Data (`instance/data.py`):** COCO 2017, 6 native classes: person, bicycle, car, motorcycle, bus, truck. That gives 70,082 train images and 2,968 val images containing at least one of them.
  - Images are letterboxed to 640.
  - Training augmentation: scale 0.5–1.6x with random crop/placement, horizontal flip, and brightness/contrast/saturation jitter.
  - Polygons are rasterised directly at the output size.
  - Crowd regions are kept for evaluation only.
- **Evaluation (`instance/evaluate.py`):** COCO-style mask AP (AP, AP50, AP75, APs/m/l, per class), with crowd regions ignored. It is a re-implementation of `COCOeval` (segm). `tools/test_instance_eval.py` checks it against pycocotools (test reference only) and it matches exactly.

### 3.6 Training setup (`tools/train_instance.py`)

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 1e-4, weight decay 0.05, grad-norm clip 0.1 |
| Schedule | 1000-step linear warm-up, then cosine to 1% |
| Batch / steps / input | 8 / 30,000 / 640 x 640 |
| Precision | encoder FP16; adapter + decoder under AMP (FP16) with GradScaler |
| Init | adapter warm-started from Step 2b (`adapter_frozen.pt`); decoder from scratch |
| T4 cost | 1.75 s per training step, about 12 GB peak; inference about 58 ms per image (batch 8, FP16) |

Most of a training step's time is the adapter's backward pass, the `grid_sample` deformable attention (about 0.9 s of 1.7 s in the profile).

## Other modules

- `data/coco.py`, `data/nuimages.py`, `data/rle.py`: the earlier 5-class loaders (Step 2b) and a pure-Python COCO RLE decoder.
- `adapter/instance_head.py`: the earlier single-scale query head (Step 2b), kept for reference. It is replaced by `instance/`.
