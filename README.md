# How To run training:

Step 1: Clone this repository.

- Install pytorch from the website depending upon hardware.
- Install requirements.txt:

```bash
cd YOLOX
pip install -r requiremnets.txt
pip install -v -e .  # yolox building
cd ..
```

Dataset Format:

```bash
project_root/
    data/
        images/<int>.png
        masks/<int>.tif
```

- Prepare the Dataset:

```bash
python tools/prepare_coco_dataset.py
```

- Download the weights:

```bash
mkdir weights
cd weigths
wget https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
cd ..
```

- Adjust the hyperparameters in the file:

```bash
<your_project_root>/YOLOX/exps/default/yolox_polyp_config.py
```

[NOTE: keep the eval_interval > max_epochs to avoid the error - some error is there but still training works]

- Start the training:

```bash
cd YOLOX
python tools\train.py -f exps\default\yolox_polyp_config.py -d 1 -b 2 -o -c ..\weights\yolox_s.pth
```
