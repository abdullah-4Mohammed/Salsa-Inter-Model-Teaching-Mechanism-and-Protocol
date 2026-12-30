# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Fetches a small sample of VinDr-CXR, a restricted PhysioNet set with radiologists' boxes.

Only a person who signed its agreement may run this, on their own machine. The place of the files (VINDR_SOURCE)
and the keys come from the environment. Images are reduced at once and the originals are not kept.
Nothing from this set may enter the repository, a report with single cases, or an outside service.
"""
import io
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments import settings as cfg

HERE = cfg.ROOT / "raw" / "vindr"
OTHERS = 600  # images without any of the three target findings
SIZES = (224, 512)


def one(name):
    import boto3
    import pydicom
    from PIL import Image
    from pydicom.pixels import apply_voi_lut
    bucket, prefix = os.environ["VINDR_SOURCE"].split("|")
    try:
        body = boto3.client("s3", region_name="us-east-1").get_object(Bucket=bucket, Key=f"{prefix}/test/{name}.dicom")["Body"].read()
        ds = pydicom.dcmread(io.BytesIO(body))
        x = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            x = x.max() - x
        low, high = np.percentile(x, [0.5, 99.5])
        im = Image.fromarray((np.clip((x - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8))
        shape = x.shape
        return name, [np.asarray(im.resize((s, s), Image.BILINEAR)) for s in SIZES], shape, None
    except Exception as error:  # one unreadable file must not stop the rest
        return name, None, None, type(error).__name__


def main():
    labels = pd.read_csv(HERE / "annotations" / "image_labels_test.csv").set_index("image_id")
    target = labels[["Cardiomegaly", "Pleural effusion", "Pneumothorax"]].max(axis=1) > 0
    rest = labels.index[~target].to_series().sample(OTHERS, random_state=0)
    names = list(labels.index[target]) + list(rest)
    images, kept, shapes, failed = {s: [] for s in SIZES}, [], [], []
    with ProcessPoolExecutor(6) as pool:
        for name, made, shape, error in pool.map(one, names, chunksize=4):
            if error:
                failed.append(error)
                continue
            kept.append(name)
            shapes.append(shape)
            for s, x in zip(SIZES, made):
                images[s].append(x)
            if len(kept) % 100 == 0:
                print(len(kept), flush=True)
    for s in SIZES:
        np.save(HERE / f"sample_{s}.npy", np.stack(images[s]))
    pd.DataFrame({"image_id": kept, "height": [a for a, _ in shapes], "width": [b for _, b in shapes]}).to_csv(HERE / "sample.csv", index=False)
    print("kept", len(kept), "with a target finding", int(target.sum()), "of", len(labels), "failed", pd.Series(failed).value_counts().to_dict())
    print("VINDR_DONE", flush=True)


if __name__ == "__main__":
    main()
