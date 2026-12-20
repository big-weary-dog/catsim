"""Diagnostic plot of a feature track: paw fore-aft traces (body frame), body length and confidence. usage: plot.py FEAT.npz OUT.png"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); pts = list(d["points"]); pos = d["pos"]; t = d["t_real"]
fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for l, c in zip(("FL", "FR", "HL", "HR"), ("r", "b", "orange", "c")):
    ax[0].plot(t, pos[:, pts.index(f"{l}_paw"), 0], c, label=l)
    ax[1].plot(t, pos[:, pts.index(f"{l}_paw"), 1], c)
ax[0].legend(ncol=4); ax[0].set_ylabel("paw fore-aft / L"); ax[1].set_ylabel("paw up / L")
ax[2].plot(t, d["pitch_deg"]); ax[2].set_ylabel("trunk pitch deg"); ax[2].set_xlabel("real time s")
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=70)
