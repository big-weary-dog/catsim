"""Shared loading helpers for the video tracks."""
import numpy as np, pandas as pd

LEGS = {  # leg -> (proximal, middle, paw) SuperAnimal-Quadruped keypoints
    "FL": ("front_left_thai", "front_left_knee", "front_left_paw"),
    "FR": ("front_right_thai", "front_right_knee", "front_right_paw"),
    "HL": ("back_left_thai", "back_left_knee", "back_left_paw"),
    "HR": ("back_right_thai", "back_right_knee", "back_right_paw"),
}


def load(h5):
    d = pd.read_hdf(h5)
    d.columns = d.columns.droplevel([0, 1])
    names = list(dict.fromkeys(d.columns.get_level_values(0)))
    xy = {b: d[b][["x", "y"]].values.astype(float) for b in names}
    lk = {b: d[b]["likelihood"].values.astype(float) for b in names}
    return xy, lk
