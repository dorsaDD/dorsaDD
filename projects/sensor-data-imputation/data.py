"""Read attributed UCI HAR archive; download on request."""
import io
import zipfile
import urllib.request
from pathlib import Path
import numpy as np

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ROOT = "UCI HAR Dataset/"
LABELS = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]

def download(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    return path

def load_split(path, split, groups):
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    with zipfile.ZipFile(download(path)) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
            def read(name):
                return np.loadtxt(io.BytesIO(z.read(ROOT + split + "/" + name)))
            channels = [read(f"Inertial Signals/{g}_{axis}_{split}.txt")
                        for g in groups for axis in "xyz"]
            y = read(f"y_{split}.txt").astype(int)
            subject = read(f"subject_{split}.txt").astype(int)
    return np.stack(channels, axis=1), y, subject
