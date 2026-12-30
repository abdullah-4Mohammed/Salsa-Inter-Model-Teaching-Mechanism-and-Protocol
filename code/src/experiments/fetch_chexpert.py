# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Fetches a small sample of CheXpert Plus, a restricted research-only set from Stanford AIMI.

Only a person whose account was granted access may run this, on their own machine. The access key (REDIVIS_TOKEN)
comes from the environment. Images are reduced at once and the originals are not kept. Report texts are not
fetched. Nothing from this set may enter the repository, a report with single cases, or an outside service.
"""
import io
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from experiments import settings as cfg

HERE = cfg.ROOT / "raw" / "chexpert"
API = "https://redivis.com/api/v1"
TABLES = f"{API}/tables/aimi.chexpert_plus:5yyj"
WITH_TARGET, OTHERS = 400, 600
SIZES = (224, 512)


def get(url, tries=4):
    for k in range(tries):
        try:
            ask = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['REDIVIS_TOKEN']}"})
            with urllib.request.urlopen(ask, timeout=300) as answer:
                return answer.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def rows(table, only=None):
    text = get(f"{TABLES}.{table}/rows?format=jsonl" + (f"&selectedVariables={','.join(only)}" if only else ""))
    return pd.DataFrame([json.loads(line) for line in text.splitlines() if line.strip()])


def one(file_id):
    try:
        with Image.open(io.BytesIO(get(f"{API}/rawFiles/{file_id}"))) as im:
            x = np.asarray(im.convert("L") if im.mode != "I;16" else im, np.float32)
        low, high = np.percentile(x, [0.5, 99.5])
        im = Image.fromarray((np.clip((x - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8))
        return [np.asarray(im.resize((s, s), Image.Resampling.BILINEAR)) for s in SIZES], x.shape, None
    except Exception as error:  # one unreadable file must not stop the rest
        return None, None, type(error).__name__


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    HERE.chmod(0o700)
    files = rows("png_train", ["file_id", "file_name"])
    files = files[files["file_name"].str.contains("frontal")]
    label_files = rows("chexpert_labels", ["file_id", "file_name"]).set_index("file_name")["file_id"]
    # Checked against the report texts: only this label file matches its own image paths. In report_fixed.json and
    # findings_fixed.json the labels do not belong to the path they are listed under.
    text = get(f"{API}/rawFiles/{label_files['impression_fixed.json']}").decode()
    labels = pd.DataFrame([json.loads(line) for line in text.splitlines() if line.strip()])
    print("frontal images", len(files), "label rows", len(labels), "label columns", list(labels.columns), flush=True)
    key = r"(patient\d+/study\d+/view\d+_[a-z]+)"
    files["key"], labels["key"] = files["file_name"].str.extract(key)[0], labels["path_to_image"].str.extract(key)[0]
    table = files.merge(labels.drop_duplicates("key"), on="key")
    facts = rows("df_chexpert_plus_240401", ["path_to_image", "ap_pa", "age", "sex"])
    facts["key"] = facts.pop("path_to_image").str.extract(key)[0]
    table = table.merge(facts.drop_duplicates("key"), on="key", how="left")
    table["patient"] = table["key"].str.split("/").str[0]
    table = table.sample(frac=1, random_state=0).drop_duplicates("patient")  # one image per patient
    target = (table[["Cardiomegaly", "Pleural Effusion", "Pneumothorax"]] == 1).any(axis=1)
    pick = pd.concat([table[target].head(WITH_TARGET), table[~target].head(OTHERS)]).reset_index(drop=True)
    print("matched", len(files), "patients", len(table), "share with a target finding", round(float(target.mean()), 3), flush=True)
    images, good, shapes, failed = {s: [] for s in SIZES}, [], [], []
    with ThreadPoolExecutor(6) as pool:
        for k, (made, shape, error) in enumerate(pool.map(one, pick["file_id"])):
            if error:
                failed.append(error)
                continue
            good.append(k)
            shapes.append(shape)
            for s, x in zip(SIZES, made):
                images[s].append(x)
            if len(good) % 100 == 0:
                print(len(good), flush=True)
    for s in SIZES:
        np.save(HERE / f"sample_{s}.npy", np.stack(images[s]))
    pick = pick.iloc[good].assign(height=[a for a, _ in shapes], width=[b for _, b in shapes])
    pick.drop(columns=["file_id"]).to_csv(HERE / "sample.csv", index=False)
    print("kept", len(good), "failed", pd.Series(failed, dtype=str).value_counts().to_dict())
    print("CHEXPERT_DONE", flush=True)


if __name__ == "__main__":
    main()
