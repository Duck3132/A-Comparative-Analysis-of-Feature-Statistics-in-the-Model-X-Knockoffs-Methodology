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
# 0, 0.5, 0.625, 0.75, 0.875, 1, 

# powers = []
# fdps = []
# rel_norms = []
for emp_cov in [0, 0.5, 0.625, 0.75, 0.875, 1]:
    try:
        results = Parallel(n_jobs=2, return_as="generator")(
                        delayed(safe_iter)(emp_cov = emp_cov, Sigma = Sigma)
                        for j in range(2)
                    )
        results = list(tqdm(results, total=2))

            # powers.extend([r["power"] for r in results])
            # fdps.extend([r["fdp"] for r in results])
            # rel_norms.extend([r["rel_norm"] for r in results])


            # power = []
            # fdp = []
            # rel_norm = []

            # for j in range(200):
            #     print(f"starting {j}")
            #     res = safe_iter(emp_cov = emp_cov, Sigma = Sigma)
            #     power.append(res["power"])
            #     fdp.append(res["fdp"])
            #     rel_norm.append(res["rel_norm"])
            #     print(f"finished {j}")

            # res = pd.DataFrame({
            #         "power": powers, "fdr": fdps, "rel_norm": rel_norms
            #     })

            # res.to_csv(f"/home/lars/code/results/replication/replication_{emp_cov}_interval_{interval}.csv")
        power_lcd = [r["power"] for r in results]
        power_mlr_lin = [r["power_mlr_lin"] for r in results]
        power_mlr_spline = [r["power_mlr_spline"] for r in results]
        power_pink = [r["power_pink"] for r in results]
        power_boost = [r["power_boost"] for r in results]

        fdp_lcd = [r["fdp"] for r in results]
        fdp_mlr_lin = [r["fdp_mlr_lin"] for r in results]
        fdp_mlr_spline = [r["fdp_mlr_spline"] for r in results]
        fdp_pink = [r["fdp_pink"] for r in results]
        fdp_boost = [r["fdp_boost"] for r in results]

        rel_norms = [r["rel_norm"] for r in results]

        final = pd.DataFrame([{
                    "power_lcd": np.mean(power_lcd), "fdr_lcd": np.mean(fdp_lcd),
                    "power_mlr_lin": np.mean(power_mlr_lin), "fdr_mlr_lin": np.mean(fdp_mlr_lin),
                    "power_mlr_spline": np.mean(power_mlr_spline), "fdr_mlr_spline": np.mean(fdp_mlr_spline),
                    "power_pink": np.mean(power_pink), "fdr_pink": np.mean(fdp_pink),
                    "power_boost": np.mean(power_boost), "fdr_boost": np.mean(fdp_boost),
                    "sd_power_lcd": np.std(power_lcd), "sd_fdr_lcd": np.std(fdp_lcd),
                    "sd_power_mlr_lin": np.std(power_mlr_lin), "sd_fdr_mlr_lin": np.std(fdp_mlr_lin),
                    "sd_power_mlr_spline": np.std(power_mlr_spline), "sd_fdr_mlr_spline": np.std(fdp_mlr_spline),
                    "sd_power_pink": np.std(power_pink), "sd_fdr_pink": np.std(fdp_pink),
                    "sd_power_boost": np.std(power_boost), "sd_fdr_boost": np.std(fdp_boost),
                    "rel_norm": np.mean(rel_norms), "sd_rel_norm": np.std(rel_norms),
                }])
        final.to_csv(f"/home/lars/code/results/replication/replication_{emp_cov}_final.csv")

    except Exception as e:
        print(f"skipping rel norm {emp_cov} because {e}")

    # finally:
    #     final = pd.DataFrame([{
    #                 "power": np.mean(powers), "fdr": np.mean(fdps), "rel_norm": np.mean(rel_norms),
    #                 "sd_power": np.std(powers), "sd_fdr": np.std(fdps), "sd_rel_norm": np.std(rel_norms),
    #             }])
    #     final.to_csv(f"/home/lars/code/results/replication/replication_{emp_cov}_final.csv")