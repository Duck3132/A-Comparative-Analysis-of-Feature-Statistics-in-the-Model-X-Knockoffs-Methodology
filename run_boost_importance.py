import numpy as np
import knockpy
import warnings
import pandas as pd
from scipy.special import expit
from functions import get_results
from boost_importance import get_importance
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from joblib import Parallel, delayed
import os


print("starting")

def apply_transform(x, tcode):
    """
    Applies the FRED-MD transformation corresponding to the given transformation code
    to a raw series.

    Parameters
    ----------
    x: pd.Series
        the raw (untransformed) series
    tcode: int
        FRED-MD transformation code (1 = none, 2 = first difference, 3 = second
        difference, 4 = log, 5 = log first difference, 6 = log second difference,
        7 = delta of the percent change)

    Returns
    -------
    pd.Series
        the transformed series (None for unknown codes)
    """
    if tcode == 1: return x                          # no transform
    if tcode == 2: return x.diff()                   # first difference
    if tcode == 3: return x.diff().diff()            # second difference
    if tcode == 4: return np.log(x)                  # log
    if tcode == 5: return np.log(x).diff()           # log first difference (growth rate)
    if tcode == 6: return np.log(x).diff().diff()    # log second difference
    if tcode == 7: return x.pct_change() - x.pct_change().shift(1)  # delta percent change

def load_and_transform_FRED_MD():
    """
    Loads the raw FRED-MD dataset (data/2026-03-MD.csv), applies the per-column
    transformation codes stored in its first row, drops columns with more than 10
    missing values and any remaining rows with NAs, and standardizes each variable
    to zero mean and unit variance.

    Returns
    -------
    np.ndarray
        the standardized, transformed data matrix (observations x variables)
    """
    #load and transform FRED-MD dataset
    md = pd.read_csv("data/2026-03-MD.csv")

    # first row is transformation codes
    tcodes = md.iloc[0, 1:].astype(int)   
    # remove row with the codes
    md = md.iloc[1:].reset_index(drop=True) 

    md = md.set_index('sasdate')

    # transform the variables
    transformed = pd.DataFrame(index=md.index)
    too_many_na = []
    transformed = pd.concat(
                    [apply_transform(md[col].astype(float), tcodes[col]).rename(col) for col in md.columns],
                    axis=1)
    for col in transformed.columns:
        if transformed[col].isna().sum() > 10:
            too_many_na.append(col)

    # drop columns with too many NA values (removes 10 columns and 9 rows)
    transformed = transformed.drop(columns=too_many_na)
    # drop remaining rows with NA values
    transformed = transformed.dropna()

    # standardize variables to have 0 mean and unit variance
    transformed_std = StandardScaler().fit_transform(transformed)

    return transformed_std

n_runs = 30
max_attempts = 5
n_nonnull = 30



for i in range(6,11):

    if i == 6:
        n = 1500
        p = 200
        rho = 0.5
        Sigma = knockpy.dgp.AR1(p=p, rho=rho)
        cov_structure = "AR"
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        all_n_pairs = [0]
        beta = ["random"]
        
    elif i == 7:
        n = 400
        p = 500
        rho = 0.5
        Sigma = knockpy.dgp.AR1(p=p, rho=rho)
        cov_structure = "AR"
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        all_n_pairs = [0]
        beta = ["random"]

    elif i == 8:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = transformed_std.shape[0]
        p = transformed_std.shape[1]
        trans =  [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        all_n_pairs = [0]
        rho = 0.5
        beta = ["random"]

    elif i == 9:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 1500
        p = transformed_std.shape[1]
        trans =  [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        all_n_pairs = [0]
        rho = 0.5
        beta = ["random"]

    elif i == 10:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 100
        p = transformed_std.shape[1]
        trans =  [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        all_n_pairs = [0]
        rho = 0.5
        beta = ["random"]

    for transformation in trans:
        for n_pairs in all_n_pairs:

            importance_df = pd.DataFrame()
            importance_frac_df = pd.DataFrame()

            print(f"{i}: trans {transformation}, pairs {n_pairs}")
            
            try:
                results = Parallel(n_jobs=6, return_as="generator")(
                    delayed(get_importance)(j, sim_name = f"sim_{i}", n = n, p = p, Sigma = Sigma, beta = beta, magnitude = 1.5,
                                n_runs=n_runs, transformations=transformation, n_pairs = n_pairs, n_nonnull=n_nonnull, n_jobs=1)
                    for j in range(n_runs)
                )
                results = list(tqdm(results, total=n_runs))


                importance_df = pd.DataFrame(
                    np.vstack([[r["beta"] for r in results],
                           [r["var_transformation"] for r in results],
                           [r["importance_X"] for r in results],
                           [r["importance_Xk"] for r in results],
                           [r["selected"] for r in results],
                           [[r["R_base"]]*p for r in results]]).T,
                    columns = [f"beta_{it+1}" for it in range(n_runs)] +
                              [f"transformation_{it+1}" for it in range(n_runs)] + 
                              [f"importance_{it+1}" for it in range(n_runs)] + 
                              [f"importance_Xk_{it+1}" for it in range(n_runs)] + 
                              [f"selected_{it+1}" for it in range(n_runs)] + 
                              [f"R_{it+1}" for it in range(n_runs)]
                )


                importance_true_df = pd.DataFrame(
                    np.vstack([[r["beta"] for r in results],
                           [r["var_transformation"] for r in results],
                           [r["importance_X_true"] for r in results],
                           [r["importance_Xk_true"] for r in results],
                           [r["selected_true"] for r in results],
                           [[r["R_true"]]*p for r in results]]).T,
                    columns = [f"beta_{it+1}" for it in range(n_runs)] +
                              [f"transformation_{it+1}" for it in range(n_runs)] + 
                              [f"importance_{it+1}" for it in range(n_runs)] + 
                              [f"importance_Xk_{it+1}" for it in range(n_runs)] + 
                              [f"selected_{it+1}" for it in range(n_runs)] +
                              [f"R_{it+1}" for it in range(n_runs)]
                )

                tran_name = ""
                if transformation is not None:
                    tran_name += "_".join(str(k) for k in transformation.keys())
                if n_pairs != 0:
                    tran_name += f"_pairs_{n_pairs}"

                folder = f"/home/lars/code/results/boost_importance/sim_{i}"
                os.makedirs(folder, exist_ok = True)
                importance_df.to_csv(f"{folder}/sim_{i}_boost_importance_{tran_name}.csv")
                importance_true_df.to_csv(f"{folder}/sim_{i}_boost_importance_true_{tran_name}.csv")

                

            except RuntimeError as e:
                if "dpotrf" not in str(e):
                    print(f"skipping simulation {i}, {transformation}, n pairs {n_pairs} because of other error: {e}")
                    continue
                else:
                    print(f"skipping simulation {i}, {transformation}, n pairs {n_pairs} because of known error: {e}")
                    continue
            except Exception as e:
                print(f"skipping simulation {i}, becasue {e}")
                continue
