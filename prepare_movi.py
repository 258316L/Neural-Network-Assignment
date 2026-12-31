"""Download a MOVi-A subset (1000 train, 100 test videos) in the layout STEVE expects."""
import argparse
import os

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image

tf.config.set_visible_devices([], "GPU")  # leave the GPUs to PyTorch


def dump(split, n, out, masks=False):
    ds = tfds.load("movi_a/128x128:1.0.0", data_dir="gs://kubric-public/tfds", split=split)
    for i, rec in enumerate(tfds.as_numpy(ds.take(n))):
        d = f"{out}/{i:08}"
        os.makedirs(d, exist_ok=True)
        for t, frame in enumerate(rec["video"]):
            Image.fromarray(frame).save(f"{d}/{t:08}_image.png")
            if masks:
                seg = rec["segmentations"][t][..., 0]
                for k in range(11):  # background + up to 10 objects
                    mask = ((seg == k) * 255).astype(np.uint8)
                    Image.fromarray(mask).save(f"{d}/{t:08}_mask_{k:02}.png")
        if (i + 1) % 50 == 0:
            print(f"{split}: {i + 1}/{n}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/kaggle/temp")
    args = p.parse_args()
    dump("train", 1000, f"{args.out}/train")
    dump("validation", 100, f"{args.out}/eval", masks=True)
