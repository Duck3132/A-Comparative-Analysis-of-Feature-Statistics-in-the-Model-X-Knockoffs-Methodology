from replication import safe_iter
import knockpy
from joblib import Parallel, delayed
from tqdm import tqdm
import pandas as pd
import numpy as np
import warnings
# ignore warnings about feature names from lightGBM as they don't matter
warnings.filterwarnings("ignore", message="X does not have valid feature names")

Sigma = knockpy.dgp.AR1(p=1500, rho=0.3)/800

for emp_cov in [0, 0.5, 0.625, 0.75, 0.875, 1]:
    try:
        results = Parallel(n_jobs=2, return_as="generator")(
                        delayed(safe_iter)(emp_cov = emp_cov, Sigma = Sigma)
                        for j in range(200)
                    )
        results = list(tqdm(results, total=200))

        power_lcd = [r["power"] for r in results]
        
        fdp_lcd = [r["fdp"] for r in results]
        
        rel_norms = [r["rel_norm"] for r in results]

        final = pd.DataFrame([{
                    "power_lcd": np.mean(power_lcd), "fdr_lcd": np.mean(fdp_lcd),
                    "sd_power_lcd": np.std(power_lcd), "sd_fdr_lcd": np.std(fdp_lcd),
                    "rel_norm": np.mean(rel_norms), "sd_rel_norm": np.std(rel_norms),
                }])
        final.to_csv(f"/home/lars/code/results/replication/replication_{emp_cov}_final.csv")

    except Exception as e:
        print(f"skipping rel norm {emp_cov} because {e}")