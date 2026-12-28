# LiDAE

## Real-fog vehicle detection · 12-04-v1

LiIA predicts image-specific filter parameters and is trained jointly with the detector.
The results below use the same dehazing initialization before joint training for all
four detectors. VFNet uses a three-class head in both runs.

| Detector | Baseline mAP | LiDAE mAP | Paired gain (pp) | Baseline FPS | LiDAE FPS |
|---|---:|---:|---:|---:|---:|
| FCOS | 30.17 ± 0.36 | 33.42 ± 0.65 | +3.25 ± 0.69 | 53.72 | 46.95 |
| ATSS | 28.97 ± 0.03 | 32.47 ± 0.89 | +3.51 ± 0.89 | 51.18 | 44.84 |
| GFL | 31.42 ± 0.66 | 34.31 ± 0.67 | +2.88 ± 1.14 | 50.65 | 44.64 |
| VFNet | 31.02 ± 0.58 | 33.59 ± 0.69 | +2.57 ± 1.26 | 45.69 | 40.14 |

For each seed (0, 1, 2), we average mAP equally over RDDTS, UAVDT-night and
DroneVehicle. Values are means ± sample standard deviations across seeds.
Gains use paired, unrounded scores. FPS is measured on an RTX 4090 D at batch size 1.

- [Table II, per-seed measurements and verification](benchmarks/12-04-v1/)
- [LiIA 12-04-v1 PyTorch front end and optional fused CUDA inference](liia_1204/)

The new front end is packaged separately from the original MMDetection integration.
The earlier checkpoints and configs below belong to the original release and do
not reproduce these numbers.

## Dataset images and evaluation splits

Download images from the original providers and follow their terms of use.
The two external subsets use selected frames, not the complete source splits.

| Dataset | Images | Selection |
|---|---|---|
| [HazyDet](https://github.com/GrokCV/HazyDet) | [Baidu Netdisk](https://pan.baidu.com/s/1KKWqTbG1oBAdlIZrTzTceQ?pwd=grok) · `grok` | 8,000 train / 1,000 validation / 2,000 paired test images |
| RDDTS | [HazyDet archive](https://pan.baidu.com/s/1KKWqTbG1oBAdlIZrTzTceQ?pwd=grok) · `grok` | 600 images, 19,296 boxes |
| [UAVDT-night](https://sites.google.com/view/grli-uavdt/) | [UAVDT-Benchmark-M](https://drive.google.com/file/d/1m8KA6oPIRK_Iwt9TYFquC87vBc_8wRVc/view?usp=sharing) | 1,000 frames, 20,128 boxes |
| [DroneVehicle](https://github.com/VisDrone/DroneVehicle) | [Train](https://pan.baidu.com/s/1ptZCJ1mKYqFnMnsgqEyoGg?pwd=ngar) · [Val](https://pan.baidu.com/s/1e6e9mESZecpME4IEdU8t3Q?pwd=jnj6) · [Test](https://pan.baidu.com/s/1JlXO4jEUQgkR1Vco1hfKhg?pwd=tqwc) | 1,040 RGB images, 27,087 boxes |

For UAVDT-night, match the original frame names in sequences M1004, M1005,
M1006, M1008 and M1009 to the COCO image paths. For DroneVehicle, use
`manifest.csv` to select 664/54/322 RGB images from train/val/test. The
`image_source` column refers to [McCheng/DroneVehicle](https://huggingface.co/datasets/McCheng/DroneVehicle)
or [DroneVehicleNoBorder](https://huggingface.co/datasets/nonameplease/DroneVehicleNoBorder).
Read `zip_member`, crop `border_removed` pixels on each side, then save as
`images/<image>`. A zero value means no cropping. Use
`annotations_coco_unified.json` for evaluation.

## Annotations and checkpoints

[Download LiDAE 12-04-v1 on Baidu Netdisk](https://pan.baidu.com/s/1kc3UJ5qh9gWM3EM3l1Bgag?pwd=mdya) · Access code: `mdya`

Use the files below for Table II. Each detector ZIP contains seeds 0, 1 and 2.
The VFNet baseline and VFNet-LiDAE both use three classes.

| Detector | Baseline | LiDAE |
|---|---|---|
| FCOS | `fcos_Baseline.zip` | `fcos_LiDAE.zip` |
| ATSS | `atss_Baseline.zip` | `atss_LiDAE.zip` |
| GFL | `gfl_Baseline.zip` | `gfl_LiDAE.zip` |
| VFNet | `vfnet_Baseline.zip` | `vfnet_LiDAE.zip` |

- **Initialization** · `LiIA_1204_pretrained.zip` contains the common LiIA checkpoint used before joint training.
- **Annotations** · `LiDAE_Annotations.zip` contains HazyDet train/val/test COCO annotations, the three evaluation splits and the DroneVehicle RGB selection manifest. Download the [original images](#dataset-images-and-evaluation-splits) separately.
- **Verification** · Run `python verify_downloads.py` in the folder containing all ten ZIPs, `checkpoints.csv` and `SHA256SUMS.txt`. The [checkpoint manifest](benchmarks/12-04-v1/checkpoints.csv) maps the original hashes in [timing.csv](benchmarks/12-04-v1/timing.csv) to the exported files. The exports contain model parameters without optimizer state or training logs.

For the three real-fog evaluations, use these paths inside the annotation ZIP:

- RDDTS: `annotations/HazyDet/RDDTS/test_coco.json`
- UAVDT-night: `annotations/RDDTS-external/UAVDT/night-fog/annotations_coco.json`
- DroneVehicle: `annotations/RDDTS-external/DroneVehicle/fog/annotations_coco_unified.json` and the adjacent `manifest.csv`

The root of `LiDAE_12-04-v1_20261228` contains the current release. The nested
`LiDAE_论文实验_20261225` folder preserves comparison models, ablations, logs,
predictions and source notes. Its historical manifests still list eight older
detector ZIPs that were removed. Use the root manifests for Table II.

## Requirements
- opencv-python~=4.11.0.86
- numpy~=2.1.2
- torch~=2.6.0+cu126
- torchvision~=0.21.0+cu126
- mmdeploy~=1.3.1
- onnx~=1.17.0
- mmengine~=0.10.7
- packaging~=25.0
- mmcv~=2.2.0
- PyYAML~=6.0.2
- prettytable~=3.16.0
- setuptools~=78.1.1
- tqdm~=4.67.1
- rich~=14.0.0
- matplotlib~=3.10.3
- six~=1.17.0
- addict~=2.4.0
- scipy~=1.15.3
- pillow~=11.0.0
- easydict~=1.13
- terminaltables~=3.1.10
- pycocotools~=2.0.8
- shapely~=2.1.0
- requests~=2.32.3

## Original release · base configuration
Without tweaking hyperparameters carefully, the default configuration files provided in the `configs` folder can be directly used for many detectors:
```bash
optim_wrapper = dict(
    clip_grad=dict(max_norm=15, norm_type=2),
    optimizer=dict(lr=0.01, momentum=0.9, type='SGD', weight_decay=0.0001),
    paramwise_cfg=dict(bias_decay_mult=0.0, bias_lr_mult=2.0),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0, by_epoch=False, end=1000, start_factor=0.001,
        type='LinearLR'),
    dict(
        begin=0,
        by_epoch=True,
        end=12,
        gamma=0.1,
        milestones=[8,11],
        type='MultiStepLR')
]
```

## Original release · training and inference

Use the original configuration downloads below and place the files under `configs/` with the names used here.

Train FCOS-LiDAE
```bash
python tools/train.py configs/FCOS_LiDAE.py --work-dir work-dir_FCOS_LiDAE
```

Train ATSS-LiDAE
```bash
python tools/train.py configs/ATSS_LiDAE.py --work-dir work-dir_ATSS_LiDAE
```

Train GFL-LiDAE
```bash
python tools/train.py configs/GFL_LiDAE.py --work-dir work-dir_GFL_LiDAE
```

Test FCOS-LiDAE
```bash
python tools/test.py configs/FCOS_LiDAE.py work-dir_FCOS_LiDAE/fcos_lidae.pth --work-dir work-dir_FCOS_LiDAE
```

Test ATSS-LiDAE
```bash
python tools/test.py configs/ATSS_LiDAE.py work-dir_ATSS_LiDAE/atss_lidae.pth --work-dir work-dir_ATSS_LiDAE
```

Test GFL-LiDAE
```bash
python tools/test.py configs/GFL_LiDAE.py work-dir_GFL_LiDAE/gfl_lidae.pth --work-dir work-dir_GFL_LiDAE
```

## Original release · results

### HazyDet
| | Test-mAP(%) ↑ | RDDTS-mAP(%) ↑ | Flops(G) ↓ | Params(M) ↓ |
|------------|:-------------:|:-------------:|:----------:|:-----------:|
| FCOS       | 46.5          | 22.6          | 188        | 31.544      |
| FCOS-LiDAE | 48.0          | 25.7          | 196        | 35.189      |
|            | 1.5           | 3.1           | 11         | 3.645       |
| ATSS       | 48.9          | 23.7          | 193        | 31.544      |
| ATSS-LiDAE | 50.2          | 26.6          | 201        | 35.281      |
|            | 1.3           | 2.9           | 8          | 3.737       |
| GFL        | 51.8          | 25.5          | 199        | 32.441      |
| GFL-LiDAE  | **52.5**      | **29.2**      | 203        | 35.226      |
|            | 0.7           | 3.7           | 4          | 2.785       |

### VisDrone2019
| | Test-mAP(%) ↑ | Flops(G) ↓ | Params(M) ↓ |
|------------|:-------------:|:----------:|:-----------:|
| FCOS       | 15.6          | 198        | 31.544      |
| FCOS-LiDAE | 16.3          | 207        | 35.189      |
|            | 0.7           | 8          | 3.645       |
| ATSS       | 17.9          | 203        | 31.544      |
| ATSS-LiDAE | 18.6          | 212        | 35.281      |
|            | 0.7           | 9          | 3.737       |
| GFL        | 19.3          | 206        | 32.441      |
| GFL-LiDAE  | **20.3**      | 215        | 35.226      |
|            | 1.0           | 9          | 2.785       |

## Original release · checkpoints and configurations
| name | Params(M) | model | config |
|------------|:-------------:|:-----------:|:-----------:|
| FCOS-LiDAE | 35.189 | [model](https://pan.baidu.com/s/1tN0mXuef3iwzlc7FNQflOg?pwd=jwsh) | [config](https://pan.baidu.com/s/1FBuNjFwfhq8Bav7de88n4Q?pwd=ia8b) |
| ATSS-LiDAE | 35.281 | [model](https://pan.baidu.com/s/1fjThbnnGxQtCpTbrI1RCUQ?pwd=ghtr) | [config](https://pan.baidu.com/s/1lI9OUnGsVxIdrEPixD-fng?pwd=zgpi) |
| GFL-LiDAE | 35.226 | [model](https://pan.baidu.com/s/140EL6gdftme7lyb5cMW4Sw?pwd=8vvs) | [config](https://pan.baidu.com/s/1zwjn_ISBahlVzKKIBPgJig?pwd=qq1u) |

## Acknowledgement
LiDAE is heavily inspired by many outstanding prior works, including
- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [WtConv](https://github.com/BGU-CS-VIL/WTConv)
- [IA-YOLO](https://github.com/Saleh-Ibtasham/IA-YOLO_reproduce)
- [SR-TOD](https://github.com/Hiyuur/SR-TOD)
- [CBAM](https://github.com/OpenGVLab/all-seeing)
- [HazyDet](https://github.com/GrokCV/HazyDet)

Thank the authors of above projects for open-sourcing their assets!

## Licence

This project is released under the [MIT License](LICENSE). Copyright (c) 2025 xjwwjx.
