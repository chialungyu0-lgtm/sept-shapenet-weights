# SEPT ShapeNet weights

[Download the checkpoint and inference example from the release](../../releases/tag/sept-shapenet-v1.0.0).

This SEPT point cloud reconstruction checkpoint was trained on ShapeNetCore v2 PC15k. It reconstructs a 2,048-point cloud from a 300-value latent representation. The release page records the training settings, provides a SHA-256 checksum, and shows how to run a synthetic-input inference check.

The model architecture is from [aprilbian/SEPT](https://github.com/aprilbian/SEPT).

## Training dataset and preprocessing

The checkpoint uses the **ShapeNetCore v2 PC15k** point clouds distributed by the PointFlow authors. See the [PointFlow dataset page](https://github.com/stevenygd/PointFlow#dataset) for the `ShapeNetCore.v2.PC15k.zip` download. Access and sharing are subject to the [ShapeNetCore terms](https://huggingface.co/datasets/ShapeNet/ShapeNetCore/blob/main/README.md). This repository provides the conversion script so you can prepare a local copy.

From a clone of this repository, after obtaining the ZIP:

```bash
python -m pip install numpy h5py
python convert_pc15k_hdf5.py /path/to/ShapeNetCore.v2.PC15k.zip shapenetcorev2_hdf5_2048
```

The converter writes `train.h5`, `val.h5`, and `test.h5` into the new output directory. Each file stores a float32 dataset named `data` with shape `(samples, 2048, 3)`. It preserves the ZIP's training, validation, and test splits, sorts samples by archive path, and selects 2,048 equally spaced indices per cloud. Centering and scaling are applied when the model loads the point clouds, so the HDF5 files retain the sampled XYZ coordinates.
