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

### 2026-11-29 - Project rule: pure PyTorch and Python

- No Detectron2, no MMDetection (or other detection frameworks). All models, training loops, losses and data code are plain PyTorch + Python.
- Current exception to review: `timm` is used only to build the DINOv3 ViT and load its weights. It can be replaced by our own ViT module if needed.
- Colab runtime note: the runtime was reset between sessions, so data and outputs on Colab are not persistent. Anything to keep goes into this repo (small files) or is re-generated.

### 2026-11-29 - Step 0 result: DINOv3 ViT-S/16 on a Colab T4

Ran `dinov3_demo.py` from a fresh clone of this repo on Colab (Tesla T4, PyTorch 2.14 + CUDA 13.0, timm 1.0.31) on two KITTI raw frames (drive 0005, frames 0 and 100).

| Item | Value |
|---|---|
| Model | `vit_small_patch16_dinov3.lvd1689m`, 21.6M params |
| Input | 1280 x 720, FP16, batch 1 |
| Tokens | 45 x 80 = 3,600 patch tokens + 5 prefix (CLS + 4 registers), 384-d |
| Forward time | **36.7 ms / 36.9 ms (~27 FPS)**, mean of 20 runs after 5 warm-up |
| Peak GPU memory (inference) | 0.10 GB |

![KITTI frames, original and PCA of DINOv3 patch features](results/step0_kitti_dinov3_vits16_pca.jpg)

Reading the PCA (3 main directions of the patch features shown as RGB): road / ground, buildings, trees and sky form separate colour regions, and people (the cyclist and pedestrians) stand out as their own colour without any training. That is the semantic structure the branches will build on.

Notes:

- KITTI frames are 1242 x 375 and were resized to 1280 x 720, so they are stretched vertically in this demo. Next time keep the aspect ratio (e.g. 1280 x 384 for KITTI, 1280 x 720 for 16:9 dashcam video).
- The T4 has no FlashAttention (compute capability 7.5); PyTorch's attention falls back to the memory-efficient kernel. 27 FPS for the encoder alone at 720p is a T4 baseline, not the target hardware.

### 2026-11-29 - Step 0b: switch demo data to nuScenes mini

- Dataset choice: **nuScenes v1.0-mini** (public direct download, no login, ~4.2 GB). `CAM_FRONT` is 1600 x 900 (16:9), so it scales exactly to 1280 x 720 with no distortion. Cityscapes was not used: its download needs a registered account and login. nuScenes data is under its own non-commercial terms of use.
- Added [scripts/get_nuscenes_mini_cams.sh](scripts/get_nuscenes_mini_cams.sh): downloads the mini archive and extracts only the chosen camera folders (default `CAM_FRONT`) plus the metadata tables.
- `dinov3_demo.py` changes:
  - keeps the aspect ratio by default (scale to `--width`, height follows, both rounded to the 16 px patch); `--height` still forces a fixed size. Fixes the stretched KITTI output of Step 0.
  - `--images` now accepts folders; `--max-images N` picks N frames spread over the folder.
  - writes `out/contact_sheet.jpg`, all results stacked in one 960 px wide image.
- Colab cell to run it (Colab only pulls this repo):

```bash
%cd /content
!git clone -q https://github.com/mr-intj-22/Multi-Branch-Perc.git 2>/dev/null || (cd Multi-Branch-Perc && git pull -q)
%cd /content/Multi-Branch-Perc
!bash scripts/get_nuscenes_mini_cams.sh /content/nuscenes CAM_FRONT
!python dinov3_demo.py --images /content/nuscenes/samples/CAM_FRONT --max-images 6 --out-dir out
```

Results: pending (to be added as a new entry after the run).

### 2026-11-29 - Step 0b result: DINOv3 ViT-S/16 on nuScenes mini CAM_FRONT

Ran the Step 0b Colab cell (fresh clone, Tesla T4, PyTorch 2.14.1 + CUDA 13.0, timm 1.0.31). The script downloaded nuScenes v1.0-mini (404 `CAM_FRONT` images) and processed 6 frames spread over the folder: day scenes from Boston (n008) and Singapore (n015), plus two Singapore night scenes.

| Item | Value |
|---|---|
| Model | `vit_small_patch16_dinov3.lvd1689m`, 21.6M params |
| Input | 1600 x 900 -> 1280 x 720 (aspect ratio kept, no stretching), FP16, batch 1 |
| Tokens | 45 x 80 = 3,600 patch tokens + 5 prefix (CLS + 4 registers), 384-d |
| Forward time | **36.8 - 37.2 ms per frame (~27 FPS)**, mean of 20 runs after warm-up |
| Peak GPU memory (inference) | 0.10 - 0.11 GB |

![nuScenes CAM_FRONT frames, original and PCA of DINOv3 patch features](results/step0b_nuscenes_dinov3_vits16_contact_sheet.jpg)

Reading the PCA (computed separately for each image, so colours are not comparable across rows):

- Road is one smooth region in every frame, day and night, and the lane markings and crosswalk stripes show up as texture inside it. That is a good sign for the road layout branch.
- Buildings, vegetation and sky separate into their own colour regions. Thin vertical structures (traffic-light poles, sign posts) are visible in the PCA as their own thin shapes.
- Vehicles stand out as their own blobs, distinct from the road (e.g. the white van and black pickup in row 3). Pedestrians (row 4) and distant traffic lights are only a few patches wide at 16 px per patch, so they show up only faintly. Small objects will need the higher-resolution features or a finer input.
- Night frames still separate road, sky and roadside, but with less detail; the lit vehicles in the last row are only roughly picked out.

Timing and memory match Step 0 (same 1280 x 720 token grid), so the encoder cost at 720p on a T4 is about 37 ms / 0.1 GB regardless of dataset.

### 2026-11-29 - Step 1: our own shared encoder in pure PyTorch

Goal: replace timm with our own DINOv3 ViT, so the project code is plain PyTorch, and give every branch one shared, frozen encoder interface.

- [mbp/encoder/dinov3_vit.py](mbp/encoder/dinov3_vit.py): DINOv3 ViT written from scratch to match timm's `vit_*_patch16_dinov3` (Eva, `rope_type='dinov3'`):
  - 16 px patch embedding, tokens `[CLS, 4 registers, patches]`, no absolute position embedding
  - pre-norm blocks with LayerScale (`gamma_1`, `gamma_2`), LayerNorm eps 1e-5, final LayerNorm
  - fused qkv attention via `F.scaled_dot_product_attention`; RoPE on patch tokens only (not CLS / registers), 2D axial, rotate-half layout, base 100, coordinates 0.5-centred and mapped to [-1, 1]; RoPE math in float32 even when the model is FP16 (periods recomputed, not rounded)
  - MLP: GELU (S, B, L) or SwiGLU (S+), width / depth / MLP type / qkv bias read from the checkpoint
  - weights: downloaded straight from the timm Hugging Face mirrors (not gated, DINOv3 License) and read with a ~20-line built-in safetensors reader, so no `timm`, `safetensors` or `huggingface_hub` package is needed. Cached in `~/.cache/mbp/`.
  - models: `dinov3_vits16`, `dinov3_vits16plus`, `dinov3_vitb16`, `dinov3_vitl16`
- [mbp/encoder/shared.py](mbp/encoder/shared.py): `SharedEncoder`, the interface all branches will use:
  - frozen (no grad, always eval, `requires_grad=False`), FP16 by default
  - `preprocess(uint8 images, width=1280)`: resize with aspect ratio kept, multiples of 16, ImageNet normalisation
  - `forward(x) -> EncoderOutput`: `levels` = 4 tapped blocks (default blocks 3, 6, 9, 12 of 12, 1-based) as `(B, C, h, w)` maps, each passed through the final LayerNorm (LVMT style); `last`, `cls`, `registers`, `grid`, `stride`. A clip of T frames is batch B = T.
- [tools/test_encoder_equivalence.py](tools/test_encoder_equivalence.py): compares our model with timm (timm used only as the test reference) on every block output and the final tokens, FP32 (rel. error < 1e-4) and FP16 (< 2e-2), random input and optionally a real image.
- [tools/bench_encoder.py](tools/bench_encoder.py): latency and memory for 1 frame and a 5-frame clip, writes `out/bench_encoder.json`.
- `dinov3_demo.py` still uses timm; it will be switched to `SharedEncoder` once the equivalence test passes.

Colab cell:

```bash
%cd /content
!git clone -q https://github.com/mr-intj-22/Multi-Branch-Perc.git 2>/dev/null || (cd Multi-Branch-Perc && git pull -q)
%cd /content/Multi-Branch-Perc
!python tools/test_encoder_equivalence.py --models dinov3_vits16 dinov3_vits16plus --image /content/nuscenes/samples/CAM_FRONT/$(ls /content/nuscenes/samples/CAM_FRONT | head -1)
!python tools/bench_encoder.py --models dinov3_vits16 dinov3_vits16plus
```

Results: pending (to be added as a new entry after the run).

### 2026-11-29 - Step 1 result: pure-PyTorch DINOv3 encoder on a Colab T4

Ran the Step 1 code (commit `9deea3d`) from a fresh `git pull` on Colab (Tesla T4, PyTorch 2.14.1 + CUDA 13.0). timm was used only as the test reference.

**Equivalence test** (`tools/test_encoder_equivalence.py`, 720 x 1280, random input and nuScenes `CAM_FRONT` frame `n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg`): **ALL PASS**.

| Model | Input | dtype | Final rel. error | Worst block rel. error | Cosine |
|---|---|---|---|---|---|
| `dinov3_vits16` | random | FP32 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16` | random | FP16 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16` | image | FP32 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16` | image | FP16 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16plus` | random | FP32 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16plus` | random | FP16 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16plus` | image | FP32 | 0.00e+00 | 0.00e+00 | 1.000000 |
| `dinov3_vits16plus` | image | FP16 | 0.00e+00 | 0.00e+00 | 1.000000 |

The outputs are bit-identical to timm, not just within tolerance: our ViT does the same operations in the same order on the same GPU kernels. The project code imports no timm (`mbp/` reads the safetensors checkpoint directly).

**Benchmark** (`tools/bench_encoder.py`, shared frozen encoder, FP16, random input, mean of 20 calls after 5 warm-up):

| Model | Params | MLP | Taps (1-based) | Input (H x W) | Frames per call | ms per frame | FPS | Peak GPU memory | Level shapes |
|---|---|---|---|---|---|---|---|---|---|
| `dinov3_vits16` | 21.6M | gelu-1536 | 3, 6, 9, 12 | 720 x 1280 | 1 | 36.7 | 27.3 | 0.12 GB | 4 x (1, 384, 45, 80) |
| `dinov3_vits16` | 21.6M | gelu-1536 | 3, 6, 9, 12 | 720 x 1280 | 5 | 35.0 (175.1 per call) | 28.6 | 0.37 GB | 4 x (5, 384, 45, 80) |
| `dinov3_vits16plus` | 28.7M | swiglu-1536 | 3, 6, 9, 12 | 720 x 1280 | 1 | 41.2 | 24.3 | 0.21 GB | 4 x (1, 384, 45, 80) |
| `dinov3_vits16plus` | 28.7M | swiglu-1536 | 3, 6, 9, 12 | 720 x 1280 | 5 | 38.9 (194.7 per call) | 25.7 | 0.43 GB | 4 x (5, 384, 45, 80) |

Notes:

- ViT-S/16 in pure PyTorch runs at the same speed as the timm version in Step 0 / 0b (36.7 ms vs 36.7 - 37.2 ms).
- ViT-S+/16 costs about 12% more time (+4.5 ms per frame) for 33% more parameters.
- Batching a 5-frame clip saves only 5 - 6% per frame on the T4: at 3,600 tokens the GPU is already busy with one frame.

## Cleanup: pure PyTorch only

Goal: the repo contains only plain PyTorch and Python code, with no timm anywhere.

- Removed `dinov3_demo.py`: the Step 0 / 0b demo, which imported timm. `tools/bench_encoder.py` and `SharedEncoder` replace it.
- Removed `tools/test_encoder_equivalence.py`: the only other file that imported timm (it was the reference check for Step 1). It stays in git history (commits `9deea3d` and `953e20e`) if the equivalence check needs to be run again.
- Kept `results/*.jpg` because the log entries for Step 0 and 0b point to them.
- `mbp/` and `tools/` import no timm. Weights still come from the timm Hugging Face mirrors (DINOv3 License), read by the built-in safetensors loader.

## Step 1 PCA check on Colab T4 (`tools/pca_viz.py`, commit `5e2058e`)

Ran `tools/pca_viz.py` on the same 6 nuScenes CAM_FRONT frames as the Step 0b sheet (Tesla T4, FP16, 1280 x 720 input, 45 x 80 patch grid). The features come from our shared encoder in pure PyTorch, so no timm.

- Output: [results/step1_nuscenes_shared_encoder_pca.jpg](results/step1_nuscenes_shared_encoder_pca.jpg) and its `.json`.
- Timing: first frame 392.8 ms (cold start); steady state 37.7 - 65.4 ms per frame (last four 37.7 - 45.9 ms). The mean of 104.2 ms includes the cold frame and is not a steady-state number. Step 1 benchmark: 36.7 ms per frame.
- Look: same scene layout as the Step 0b sheet (road at the bottom, buildings and sky at the top, vehicles and pedestrians visible). Colours differ because PCA is fit per image here, so the colour mapping is not comparable frame to frame.

## Step 2a: ViT-Adapter branch (`mbp/adapter/`)

Goal: add finer spatial detail on top of the frozen DINOv3 features, in plain PyTorch, following ViT-Adapter (Chen et al., ICLR 2023).

- [mbp/adapter/vit_adapter.py](mbp/adapter/vit_adapter.py):
  - `SpatialPrior`: small CNN on the raw image, giving stride 8, 16, 32 maps (384 channels).
  - `MSDeformAttn`: deformable attention written with `grid_sample`, so no custom CUDA op. Initialised as in Deformable DETR.
  - `Injector`: ViT tokens read the spatial maps and add the detail back, scaled by a learned gate (init 0.1).
  - `Extractor`: spatial tokens read the ViT tap and pick up semantics, then an FFN.
  - `ViTAdapter`: one interaction block per encoder tap (4 taps). Output: `[p3, p4, p5]` at stride 8, 16, 32.
- Design choice: the encoder taps are precomputed and frozen, so the injected result is not fed back into the ViT. The last tap's injected map is fused into the spatial maps.
- Smoke test (CPU, random input, 720 x 1280): outputs `(1, 384, 90, 160)`, `(1, 384, 45, 80)`, `(1, 384, 23, 40)`, all finite. 8.94 M trainable parameters; every parameter receives a gradient.
- Not yet trained or evaluated on real data.

## Step 2a result: ViT-Adapter on Colab T4 (commit `9aac344`)

Ran `ViTAdapter` (untrained, random init) on the 6 nuScenes CAM_FRONT frames, encoder in FP16 and adapter in FP32, on a Tesla T4.

- Encoder plus adapter: about 134 ms per frame on average, peak GPU memory 0.52 GB. The encoder alone is about 37 - 46 ms, so the adapter costs roughly 90 ms per frame in this unoptimised pure-PyTorch form.
- All outputs are finite. The backward pass gives no None or non-finite gradients. 16 LayerNorm parameters get exactly zero gradient on the first step, because the offset and weight layers start at zero. This is expected and should clear after the first update.
- [results/step2a_nuscenes_vit_adapter_p3_pca.jpg](results/step2a_nuscenes_vit_adapter_p3_pca.jpg): PCA of the stride-8 map. It is smooth, with no extra edge detail over the encoder-only PCA. The detail gain needs training, so this is not yet a measure of refinement.

## Step 2a graph: ViT-Adapter pipeline and interactions

Reference diagram for `mbp/adapter/vit_adapter.py`. Blue nodes are trained; grey is the frozen encoder. The four interaction blocks share the spatial maps `S` as they pass from block to block.

```mermaid
flowchart TB
  IMG["Image (B, 3, 720, 1280), ImageNet-normalised"]
  ENC["SharedEncoder: frozen DINOv3 ViT-S/16, FP16<br/>taps 3, 6, 9, 12 as 384 x 45 x 80"]
  SPM["SpatialPrior: CNN stem 1/4, then maps at 1/8, 1/16, 1/32"]
  IMG --> ENC
  IMG --> SPM

  SPM -->|"S0 (3 maps, 384 ch)"| I1
  ENC -->|"tap 3 (T1)"| I1
  I1["Injector 1: tap tokens query S0 maps, gated residual"]
  E1["Extractor 1: S tokens query T1 map, deform attn + FFN"]
  I1 -->|"T1' map 1/16"| E1
  E1 -->|"S1"| I2

  ENC -->|"tap 6 (T2)"| I2
  I2["Injector 2: T2 query S1 maps"]
  E2["Extractor 2: S tokens query T2' map"]
  I2 -->|"T2' map 1/16"| E2
  E2 -->|"S2"| I3

  ENC -->|"tap 9 (T3)"| I3
  I3["Injector 3: T3 query S2 maps"]
  E3["Extractor 3: S tokens query T3' map"]
  I3 -->|"T3' map 1/16"| E3
  E3 -->|"S3"| I4

  ENC -->|"tap 12 (T4)"| I4
  I4["Injector 4: T4 query S3 maps"]
  E4["Extractor 4: S tokens query T4' map"]
  I4 -->|"T4' map 1/16"| E4
  E4 -->|"S4"| OUT
  I4 -->|"T4'"| OUT

  OUT["Fusion: p3 = S4(1/8) + up(T4'), p4 = S4(1/16) + T4', p5 = S4(1/32) + resize(T4'), GroupNorm"]
  OUT --> P3["p3: 384 x 90 x 160 (stride 8)"]
  OUT --> P4["p4: 384 x 45 x 80 (stride 16)"]
  OUT --> P5["p5: 384 x 23 x 40 (stride 32)"]

  classDef frozen fill:#e5e7eb,stroke:#6b7280,color:#111
  classDef train fill:#dbeafe,stroke:#1d4ed8,color:#111
  class ENC frozen
  class SPM,I1,E1,I2,E2,I3,E3,I4,E4,OUT train
```

Notes:

- Injector: tap tokens are the query, the spatial maps are the values (deformable attention, 6 heads, 3 levels, 4 points). The result is added back, scaled by a learned per-channel gate.
- Extractor: spatial tokens are the query, the ViT tap is the value (deformable attention, 1 level), followed by an FFN.
- Data flow: the frozen encoder's taps are precomputed, so the ViT itself is never modified. Only the last injected map is fused into the outputs.

## Step 2b: nuImages mini data for the objects branch (`mbp/data/`)

Goal: instance masks for branch 1L with five classes: car, bus, truck, pedestrian, cyclist.

- Data source: nuImages v1.0-mini (same nuScenes family, real per-object masks). Download needs an account on nuscenes.org, so it is not fetched by a script.
- Class mapping: car = `vehicle.car`; bus = `vehicle.bus.*`; truck = `vehicle.truck`; pedestrian = `human.pedestrian.*`; cyclist = `vehicle.bicycle` only (nuImages has no rider class, so the rider is not included).
- [mbp/data/rle.py](mbp/data/rle.py): decodes COCO run-length masks (compressed string or uncompressed list) to a NumPy mask, in plain Python. Checked locally against pycocotools on 200 random masks (exact match). pycocotools is used only for this local check, not by the project.
- [mbp/data/nuimages.py](mbp/data/nuimages.py): `NuImagesMini` PyTorch dataset. One item = one keyframe image with uint8 image, instance masks, labels and boxes. Expected layout: `<root>/v1.0-mini/{category,sample_data,object_ann}.json` plus the image files.
- `.gitignore`: `data/` changed to `/data/` so it only ignores the root data folder, not `mbp/data/`.
- Not yet run on the real archive: the field names and layout are from the nuImages docs, and need checking on the extracted data.

## Step 2c: COCO 2017 for the objects branch (`mbp/data/coco.py`)

Goal: train branch 1L on COCO 2017, keeping only images that contain our five classes.

- Source: COCO 2017 annotations and images, from cocodataset.org (`annotations_trainval2017.zip`, `train2017` / `val2017` images).
- Class mapping: car, bus, truck, bicycle -> cyclist, person -> pedestrian. COCO's `person` also covers riders, so people on bikes count as pedestrians. Crowd annotations (`iscrowd=1`) are skipped.
- [mbp/data/coco.py](mbp/data/coco.py): `CocoObjects` keeps only images with at least one kept object (others are dropped), rasterises COCO polygons into masks, and reports per-class counts with `class_counts()`.
- Known detail: polygon filling includes the boundary pixels, so small masks come out slightly large (a 20 x 20 square gives 441 pixels, not 400).
- Tested on a synthetic COCO file (filtering, labels, mask sums, boxes). Not run on the real COCO data yet.
