"""Small synthetic illustration; this is not a clinical result."""
from pathlib import Path
import csv
import numpy as np
from arim.directional import conditional_score, acg_score

OUT=Path(__file__).resolve().parent/"synthetic_direction_scores.csv"
K=np.diag([2.,.7,.3])
directions=np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,1.]],float)
directions/=np.linalg.norm(directions,axis=1)[:,None]
with OUT.open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f);w.writerow(["synthetic_direction","rho_mm","K5_conditional_log_density","K5_ACG_RAW_log_density"])
    for j,u in enumerate(directions):
        for rho in (.5,2.,5.):
            w.writerow([j,rho,conditional_score(K,u,rho),acg_score(K,u)])
print(OUT)
