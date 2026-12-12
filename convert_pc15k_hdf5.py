"""Convert the PointFlow PC15k dataset archive to SEPT input files."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np

SPLITS = ("train", "val", "test")
POINT_COUNT = 2048


def convert(source, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(source) as archive:
        members = {split: [] for split in SPLITS}
        for name in archive.namelist():
            if name.endswith(".npy"):
                split = next((split for split in SPLITS if split in name.split("/")), None)
                if split is not None:
                    members[split].append(name)

        for split, names in members.items():
            if not names:
                raise ValueError(f"Archive has no {split} point clouds")
            names.sort()

        with TemporaryDirectory(dir=destination.parent) as temp:
            prepared = Path(temp) / "output"
            prepared.mkdir()
            for split, names in members.items():
                with h5py.File(prepared / f"{split}.h5", "w") as h5:
                    data = h5.create_dataset(
                        "data",
                        shape=(len(names), POINT_COUNT, 3),
                        dtype=np.float32,
                        chunks=(min(64, len(names)), POINT_COUNT, 3),
                        compression="lzf",
                    )
                    for index, name in enumerate(names):
                        with archive.open(name) as sample:
                            points = np.load(sample, allow_pickle=False)
                        if points.ndim != 2 or points.shape[1] != 3 or len(points) < POINT_COUNT:
                            raise ValueError(f"Expected at least {POINT_COUNT} XYZ points in {name}")
                        indices = np.linspace(0, len(points) - 1, POINT_COUNT, dtype=int)
                        data[index] = points[indices]
                print(f"Converted {split}: {len(names)} clouds")
            prepared.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ShapeNetCore.v2.PC15k.zip")
    parser.add_argument("output", type=Path, help="New directory for train.h5, val.h5, and test.h5")
    args = parser.parse_args()
    convert(args.archive, args.output)


if __name__ == "__main__":
    main()

