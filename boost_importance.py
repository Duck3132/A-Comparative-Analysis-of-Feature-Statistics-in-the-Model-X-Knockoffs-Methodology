import numpy as np
import knockpy
import warnings
from knockpy import KnockoffFilter, mlr
from knockpy import knockoff_stats as kstats
import time
from tqdm import tqdm
import os
from joblib import Parallel, delayed
import pandas as pd
from datetime import datetime
from sklearn.linear_model import LinearRegression
from lightgbm import LGBMRegressor
from collections import Counter
from scipy.stats import multivariate_t, invgamma

# ignore warnings about feature names from lightGBM as they don't matter
warnings.filterwarnings("ignore", message="X does not have valid feature names")

def get_importance(i, sim_name, n, p, Sigma, n_nonnull, beta, transformations = None, n_pairs = 0, magnitude = 3.5, disjoint = False,
                        n_runs = 30, n_jobs = 6, fdr = 0.1):
    """
    Runs one simulation iteration that records LightGBM feature importances of the
    original features and their knockoffs. The knockoff filter is run twice: once with a
    default LGBMRegressor (all features available per split), and once with an "oracle"
    model whose colsample_bynode equals the true sparsity level and whose number of trees
    is inflated so approximately the same number of nodes see at least one nonnull
    variable. For both fits the split-based importances, selections and in-sample R^2
    are returned.

    Parameters
    ----------
    i: int
        the number of the iteration (used only for parallel bookkeeping)
    sim_name: str
        name of the simulation (unused inside, kept for a consistent interface)
    n: int
        the number of observations that should be drawn
    p: int
        the number of variables (must match the dimensions of Sigma)
    Sigma: np.ndarray
        the covariance matrix used to sample X
    n_nonnull: int
        the number of nonnull variables
    beta: None, ["random"] or np.ndarray
        if None a sparse coefficient vector is created with coefficient size = magnitude,
        if ["random"] magnitudes are drawn from uniform(1, 2) with random signs,
        if np.ndarray the given vector is permuted and used
    transformations: dict or None
        dictionary mapping a transformation name ("lin", "sin", "cos", "square", "cube")
        to the number of columns receiving that transformation; None keeps all linear
    n_pairs: int
        the number of interaction pairs added to the response
        (n_pairs = 10 involves 20 variables)
    magnitude: float
        coefficient size used when beta is None
    disjoint: bool
        if True, interaction pairs only use nonnull variables that were not transformed
    n_runs: int
        the number of runs (unused inside, kept for a consistent interface)
    n_jobs: int
        the number of jobs (unused inside, kept for a consistent interface)
    fdr: float
        the nominal false discovery rate for the knockoff filter

    Returns
    -------
    dict
        beta, the per-variable transformation labels, feature importances of X and Xk,
        the selections and the model R^2 for both the base and the "true sparsity" fit.
    """
    if beta is None:
        # Create random sparse coefficients
        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=n_nonnull/p, coeff_size=magnitude)
    elif "random" in beta:
        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=n_nonnull/p, coeff_size=1.0)
        # magnitudes = invgamma.rvs(a= shape, scale= scale, size=n_nonnull)
        magnitudes = np.random.uniform(low = 1, high = 2, size = n_nonnull)
        signs = np.random.choice([-1, 1], size=n_nonnull) 
        w = np.where(beta != 0)
        beta[w] = signs * magnitudes
    else:
        n_nonnull = sum(beta != 0)
        #if beta is given permute it so while the distribution of magnitudes stays the same, the order is shuffled
        beta = np.random.permutation(beta)


    #make a list of the transformations such that they are being kept the same in each iteration (easier for the results)
    var_transformation = ["lin"] * p
    var_pairs = [None] * p

    if transformations is not None:
        #create a random permutation of the column numbers so we can slice it
        col_permute = np.random.permutation(p)
        offset = 0

        for tran, n_col in transformations.items():
            col = col_permute[offset:(offset+n_col)]
            offset += n_col
            if tran == "sin":
                for i in col:
                    var_transformation[i] = "sin"
            elif tran == "cos":
                for i in col:
                    var_transformation[i] = "cos"
            elif tran == "square":
                for i in col:
                    var_transformation[i] = "square"
            elif tran == "cube":
                for i in col:
                    var_transformation[i] = "cube"
            elif tran == "lin":
                for i in col:
                    var_transformation[i] = "lin"
    else:
        transformations = {}

    pairs = None
    if n_pairs != 0 and disjoint:
        #only construct pairs with nonnull variables that have not been transformed
        nonzero_idx = np.where((beta != 0) & ~np.isin(range(p), col_permute[0:offset]))[0]
        sample = np.random.choice(nonzero_idx, size=n_pairs * 2, replace=False)
        pairs = sample.reshape(-1, 2)

    elif n_pairs != 0 and not disjoint:
        #only construct pairs with nonnull variables
        nonzero_idx = np.where(beta != 0)[0]
        sample = np.random.choice(nonzero_idx, size=n_pairs * 2, replace=False)
        pairs = sample.reshape(-1, 2)

    # save the pairs for the output
    if pairs is not None:
        for pair in pairs:
            var_pairs[pair[0]] = pair[1]
            var_pairs[pair[1]] = pair[0]

    # Sample X
    X = np.random.multivariate_normal(mean=np.zeros(p), cov=Sigma, size=(n,))

    #transform X and build y
    tran_funcs = {
    "sin":    np.sin,
    "cos":    np.cos,
    "square": np.square,
    "cube":   lambda x: x**3,
    "lin":    lambda x: x,
    }

    # build transformed X
    X_tran = np.empty_like(X)
    for tran, func in tran_funcs.items():
        cols = np.where(np.array(var_transformation) == tran)[0]
        if len(cols) > 0:
            X_tran[:, cols] = func(X[:, cols])

    if pairs is not None:
        # indices involved in interactions
        interaction_idx = np.unique(pairs)

        # main effects mask: exclude interaction variables
        main_mask = np.ones(p, dtype=bool)
        main_mask[interaction_idx] = False

        # main effects (non-interaction variables only)
        y = X_tran[:, main_mask] @ beta[main_mask]

        #add interaction terms where we take beta to be the sqrt of product of the two betas so it is fair
        # while perserving the sign
        for pair in pairs:
            y += X_tran[:, pair[0]] * X_tran[:, pair[1]] * np.sqrt(abs(beta[pair[0]] * beta[pair[1]])) * np.sign(beta[pair[0]] * beta[pair[1]])
    
    else:
        y = X_tran @ beta

    #add noise
    y += np.random.randn(n)

    model = LGBMRegressor(verbosity = -1, n_jobs=1, feature_fraction_bynode = 1.0, colsample_bytree = 1.0)
    boost_stat = kstats.FeatureStatistic(model = model)

    kfilter = KnockoffFilter(
    ksampler="gaussian",
    fstat= boost_stat
    )

    # make selection with colsample = 1
    rejections = kfilter.forward(
        X=X,
        y=y,
        Sigma=Sigma,
        fdr=fdr
    )
        
    # extract importance in order of the original features (they are permuted in the function)
    importance = boost_stat.model.feature_importances_[boost_stat.rev_inds]
    importance_X = importance[:p]
    importance_Xk = importance[p:]

    features = np.concatenate([X, kfilter.Xk], axis=1)[:, kfilter.fstat.inds]


    R_base = boost_stat.model.score(features, y)

    # run with true sparsity
    prob = 1
    # compute probability that with the estimated sparsity level no nonnull variable will be selected
    for m in range(30):
        prob = prob * (p-30 - m)/(p-m)
    #compute the relative increase of the num trees such that we have approx the same number of nodes that contain at least one nonnull variable
    inc = 1/(1-prob) if prob != 1 else 1 # should never happen here but to be sure

    model_true = LGBMRegressor(verbosity = -1, n_jobs=1, colsample_bynode = n_nonnull/p, colsample_bytree = 1.0, n_estimators = int(100 * inc)+1)
    boost_stat_true = kstats.FeatureStatistic(model = model_true)
    W_true = boost_stat_true.fit(X = X, Xk = kfilter.Xk, y = y, groups = None)
    tau_true = knockpy.knockoff_stats.data_dependent_threshhold(W_true, fdr = fdr, offset = 1)
    rejections_true = (W_true >= tau_true).astype("float32")

    importance_true = boost_stat_true.model.feature_importances_[boost_stat_true.rev_inds]
    importance_X_true = importance_true[:p]
    importance_Xk_true = importance_true[p:]

    features = np.concatenate([X, kfilter.Xk], axis=1)[:, boost_stat_true.inds]
    R_true = boost_stat_true.model.score(features, y)


    return{
        "beta": beta,
        "var_transformation": var_transformation,
        "importance_X": importance_X,
        "importance_Xk": importance_Xk,
        "selected": rejections,
        "importance_X_true": importance_X_true,
        "importance_Xk_true": importance_Xk_true,
        "selected_true": rejections_true,
        "R_base": R_base,
        "R_true": R_true
    }

    