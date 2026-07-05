import numpy as np
import knockpy
import warnings
import pandas as pd
from scipy.special import expit
from knockpy import KnockoffFilter
from joblib import Parallel, delayed
from functions import get_results
import time
from tqdm import tqdm
import os
from sklearn.preprocessing import StandardScaler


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


for i in list(range(1,16)) + list(range(26,31)):
    
    x_ts = [False]
    all_n_pairs = [0]
    if i == 1:
        n = 1500
        p = 200
        rho = 0.5
        Sigma = None
        cov_structure = "AR"
        trans = [{"lin": p}, {"sin":p}, {"cos": p}, {"square": p}, {"cube": p}]
        all_n_pairs = [0]
        estimate_cov = False
        desired_norms = [0]
        beta = ["random"]
    elif i == 2:
        n = 400
        p = 500
        rho = 0.5
        Sigma = None
        cov_structure = "AR"
        trans = [{"lin": p}, {"sin":p}, {"cos": p}, {"square": p}, {"cube": p}]
        all_n_pairs = [0]
        beta = ["random"]
        estimate_cov = False
        desired_norms = [0]
    elif i == 3:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = transformed_std.shape[0] #797
        p = transformed_std.shape[1] #116
        trans = [{"lin": p}, {"sin":p}, {"cos": p}, {"square": p}, {"cube": p}]
        all_n_pairs = [0]
        rho = 0.5
        beta = ["random"]
        estimate_cov = False
        desired_norms = [0]
    elif i == 4:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 1500
        p = transformed_std.shape[1]
        trans = [{"lin": p}, {"sin":p}, {"cos": p}, {"square": p}, {"cube": p}]
        all_n_pairs = [0]
        rho = 0.5
        beta = ["random"]
        estimate_cov = False
        desired_norms = [0]

    elif i == 5:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 100
        p = transformed_std.shape[1]
        trans = [{"lin": p}, {"sin":p}, {"cos": p}, {"square": p}, {"cube": p}]
        all_n_pairs = [0]
        rho = 0.5
        beta = ["random"]
        estimate_cov = False
        desired_norms = [0]
    
    # start combining functions and misspecifying sigma
    elif i == 6:
        n = 1500
        p = 200
        rho = 0.5
        Sigma = None
        cov_structure = "AR"
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        estimate_cov = True
        all_n_pairs = [0]
        desired_norms =  [-1, 0]
        x_ts = [False, True]
        beta = ["random"]
    
    elif i == 7:
        n = 400
        p = 500
        Sigma = None
        cov_structure = "AR"
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = True
        all_n_pairs = [0]
        desired_norms = [-1, 0]
        x_ts = [False, True]
        beta = ["random"]

    elif i == 8:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = transformed_std.shape[0] #797
        p = transformed_std.shape[1] #116
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = True
        all_n_pairs = [0]
        desired_norms = [-1, 0]
        x_ts = [False, True]
        beta = ["random"]

    elif i == 9:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 1500
        p = transformed_std.shape[1]
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = True
        all_n_pairs = [0]
        desired_norms = [-1, 0]
        x_ts = [False, True]
        beta = ["random"]

    elif i == 10:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 100
        p = transformed_std.shape[1]
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = True
        all_n_pairs = [0]
        desired_norms = [-1, 0]
        x_ts = [False, True]
        beta = ["random"]

    # now only for lin, sin, cube
    elif i == 11:
        n = 1500
        p = 200
        rho = 0.5
        Sigma = None
        cov_structure = "AR"
        trans = [{"lin": p//3, "sin":p//3, "cube": p//3}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]

    
    elif i == 12:
        n = 400
        p = 500
        Sigma = None
        cov_structure = "AR"
        trans = [{"lin": p//3, "sin":p//3, "cube": p//3}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]


    elif i == 13:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = transformed_std.shape[0] #797
        p = transformed_std.shape[1] #116
        trans = [{"lin": p//3, "sin":p//3, "cube": p//3}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]

    elif i == 14:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 1500
        p = transformed_std.shape[1]
        trans = [{"lin": p//3, "sin":p//3, "cube": p//3}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]


    elif i == 15:
        transformed_std = load_and_transform_FRED_MD()

        # estimate sigma with ledoit wolf shrinkage (default but added for clarity)
        Sigma = knockpy.utilities.estimate_covariance(X = transformed_std, shrinkage= "ledoitwolf")[0]

        pd.DataFrame(Sigma).to_csv("/home/lars/code/results/Sigma_FRED_MD.csv")

        cov_structure = "FRED_MD"
        n = 100
        p = transformed_std.shape[1]
        trans = [{"lin": p//3, "sin":p//3, "cube": p//3}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]
    
    # additional simulations to generalize the R^2 findings (rerunning with n and p from 6-10 but with equicorrelated with covariance 0.5)
    elif i == 26:
        n = 1500
        p = 200
        rho = 0.5

        Sigma = np.full((p,p), 0.5)
        np.fill_diagonal(Sigma, 1.0)

        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        estimate_cov = False
        desired_norms = [0]
        cov_structure = "equi"

        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=30/p, coeff_size=1.0)

        beta = ["random"]
    
    elif i == 27:
        n = 400
        p = 500

        Sigma = np.full((p,p), 0.5)
        np.fill_diagonal(Sigma, 1.0)

        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        estimate_cov = False
        desired_norms = [0]

        cov_structure = "equi"

        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=30/p, coeff_size=1.0)

        beta = ["random"]

    elif i == 28:
        n = 797
        p = 116

        Sigma = np.full((p,p), 0.5)
        np.fill_diagonal(Sigma, 1.0)
        
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]
        cov_structure = "equi"

    elif i == 29:
        n = 1500
        p = 116
    
        Sigma = np.full((p,p), 0.5)
        np.fill_diagonal(Sigma, 1.0)


        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]
        cov_structure = "equi"

    elif i == 30:
        n = 100
        p = 116

        Sigma = np.full((p,p), 0.5)
        np.fill_diagonal(Sigma, 1.0)

        
        trans = [{"lin": p//5, "sin":p//5, "cos": p//5, "square": p//5, "cube": p//5}]
        rho = 0.5
        estimate_cov = False
        all_n_pairs = [0]
        desired_norms = [0]
        x_ts = [False]
        beta = ["random"]
        cov_structure = "equi"



    for transformation in trans:
        for n_pairs in all_n_pairs:
            for rel_norm in desired_norms:
                for x_t in x_ts:
                    print(f"{i}: trans {transformation}, pairs {n_pairs}, rel norm {rel_norm}, x_t {x_t}")
                    
                    try:
                        get_results(sim_name = f"sim_{i}", n = n, p = p, beta = beta, magnitude = 1.5, Sigma = Sigma, rho = rho, cov_structure=cov_structure,
                                        n_runs=n_runs, transformations=transformation, n_pairs = n_pairs, n_nonnull=n_nonnull, n_jobs=5,
                                        estimate_cov=estimate_cov, rel_norm = rel_norm, x_t = x_t)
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