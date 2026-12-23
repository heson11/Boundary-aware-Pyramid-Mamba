"""Stream selected IRRG and label archives to RAM only, never unpack the dataset on disk."""
import json
import io
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
import numpy as np
import torch
from sam2_seg.datasets.common import DATA,decode,MEAN,STD
from sam2_seg.datasets.vaihingen import SceneCrops
from sam2_seg.evaluation.windows import Area30

ARCHIVE=DATA / "Potsdam.zip"
SPLIT=json.loads(((Path(__file__).resolve().parents[2] / "configs" / "datasets" / "potsdam_reference_split.json")).read_text())
assert len(SPLIT["train"])==22 and SPLIT["validation"]==["2_10"]
assert len(set(SPLIT["train"]+SPLIT["validation"]+SPLIT["test"]))==37

@lru_cache(None)
def inner(name):
    with ZipFile(ARCHIVE) as outer:
        return ZipFile(io.BytesIO(outer.read("Potsdam/"+name+".zip")))

def array(archive,suffix):
    z=inner(archive)
    (file,)=[k for k in z.namelist() if Path(k).name.lower()==suffix.lower()]
    with Image.open(io.BytesIO(z.read(file))) as im:
        return np.array(im.convert("RGB"))

def pair(tile,train):
    assert tile in SPLIT["train" if train else "validation"]
    stem="top_potsdam_"+tile
    x=array("3_Ortho_IRRG",stem+"_IRRG.tif")
    suffix="" if train else "_noBoundary"
    archive="5_Labels_for_participants" if train else "5_Labels_all_noBoundary"
    y=decode(array(archive,stem+"_label"+suffix+".tif"))
    assert x.shape==(6000,6000,3) and y.shape==(6000,6000)
    assert not train or y.max()<6
    return x,y

class Training(SceneCrops):
    def __init__(self):
        self.scenes=[]
        self.epoch=0
        for tile in SPLIT["train"]:
            x,y=pair(tile,True)
            self.scenes.append((x,y,np.flatnonzero(y==4)))
        inner.cache_clear()

class Validation(Area30):
    def __init__(self):
        x,y=pair("2_10",False)
        self.h,self.w=y.shape
        self.y=torch.from_numpy(y.astype(np.int64))[None]
        self.x=torch.from_numpy(((x.astype(np.float32)/255.-MEAN.astype(np.float32))
                                   / STD.astype(np.float32))).permute(2,0,1).contiguous()
        self.zero=torch.tensor(-MEAN/STD,dtype=torch.float32)[:,None,None]
