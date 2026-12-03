# Dataset

This project uses the **PlantVillage** dataset: https://github.com/spMohanty/PlantVillage-Dataset

The training script looks for the images in this order:

1. `--dataset PATH` argument
2. `plant-disease-ai/dataset/` (this folder: clone the repo *into* it so that `dataset/raw/color/` exists)
3. `../PlantVillage-Dataset/` (a sibling folder next to `plant-disease-ai/`)

```bash
# option 2: put the images here
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git dataset_tmp
# then move dataset_tmp/raw into plant-disease-ai/dataset/raw
```

Only `raw/color/<Class>/*.jpg` is used. Classes are discovered from those folder names (38 today).

## Extra crops: rice and wheat

PlantVillage has no cereals. Rice and wheat come from two CC-BY-4.0 datasets on Hugging Face:

| Source | Classes |
|---|---|
| [ipartzix/Crop_Disease_Image_Dataset](https://huggingface.co/datasets/ipartzix/Crop_Disease_Image_Dataset) | Rice brown spot, leaf blast, healthy · Wheat brown rust, yellow rust, healthy |
| [Project-AgML/rice_leaf_disease_classification_india](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india) | Rice bacterial blight, blast, brown spot, tungro |

```bash
python -c "from huggingface_hub import snapshot_download as s; s('ipartzix/Crop_Disease_Image_Dataset', repo_type='dataset', local_dir='dataset/extra_download/ipartzix', allow_patterns=['Rice___*/*','Wheat___*/*'])"
python -c "from huggingface_hub import snapshot_download as s; s('Project-AgML/rice_leaf_disease_classification_india', repo_type='dataset', local_dir='dataset/extra_download/agml_rice_india')"
python training/prepare_extra_data.py     # -> dataset/extra/<Class>/ and splits/extra_*.txt
```

`prepare_extra_data.py` removes exact duplicates and groups near-duplicates (perceptual hash) so that copies of one photo
never end up on both sides of the train/test split. Any `dataset/extra/<Crop>___<Disease>/` folder is picked up by training
automatically, so more crops can be added the same way.

## Splits

`splits/` holds the official **leaf-grouped** 80/20 train/test lists, downloaded automatically from
https://huggingface.co/datasets/mohanty/PlantVillage on the first training run. Several photos of the
same physical leaf exist, so grouping by leaf stops near-duplicate images from leaking between train and test.
