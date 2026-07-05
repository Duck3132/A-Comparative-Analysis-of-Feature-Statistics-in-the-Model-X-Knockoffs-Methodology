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

from scipy.stats import multivariate_t, invgamma

# ignore warnings about feature names from lightGBM as they don't matter
warnings.filterwarnings("ignore", message="X does not have valid feature names")

def simulation_iteration(i, n, p, Sigma, n_nonnull, beta, transformations = None, n_pairs = 0, magnitude = 1.5, disjoint = False, fdr = 0.1,
                         estimate_cov = False, rel_norm = 0,  x_t = False):
    """
    estimate_cov: boolean
        should the knockoffs be constructed with an estimated covariance matrix

    alpha: float [0,1]
        proportion of the empirical covariance matrix

    x_t: bool
        should X be sampled from a t-distribution (if False from normal)

    transformations: list
            a list that says how each variable should be transformed
    for lasso:
    zstat : str:
            Two options for the variable importance measure:
            - If 'coef', uses to cross-validated (group) lasso coefficients.
            - If 'lars_path', uses the lambda value where each feature/knockoff
            enters the lasso path (meaning becomes nonzero).
            This defaults to coef.
    antisym : str
            The antisymmetric function used to create (ungrouped) feature
            statistics. Three options:
            - "CD" (Difference of absolute vals of coefficients),
            - "SM" (signed maximum).
            - "SCD" (Simple difference of coefficients - NOT recommended)
    """
    if beta is None:
        # Create random sparse coefficients
        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=n_nonnull/p, coeff_size=magnitude)
    elif "random" in beta:
        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=n_nonnull/p, coeff_size=1.0)
        magnitudes = np.random.uniform(low = 1, high = 2, size = n_nonnull)
        w = np.where(beta != 0)
        beta[w] = beta[w] * magnitudes
    else:
        n_nonnull = sum(beta != 0)
        #if beta is given permute it so while the distribution of magnitudes stays the same, the order is shuffled
        beta = np.random.permutation(beta)


    # counts = Counter(beta)
    # beta_str = ", ".join(f"{k}: {v}" for k, v in counts.items())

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
    if not x_t:
        X = np.random.multivariate_normal(mean=np.zeros(p), cov=Sigma, size=(n,))
    # sample from t-distribution with v = 5 s.t. we have finite kurtosis -> cov estimates can be reasonable
    else:
        m_shape = ((5-2)/5) * Sigma
        X = multivariate_t.rvs(loc=np.zeros(p), shape= m_shape, df=5, size=n)



    if estimate_cov:
        alpha = 0
        # estimate with ledoit wolf shrinkage so we can also use alpha = 1, when n > p (do it always for consitency)
        empirical = knockpy.utilities.estimate_covariance(X, shrinkage="ledoitwolf")[0]
        tol = 0.05
        # find the combination that gives the desired relative error
        if rel_norm == 0:
            sigma_distance = 0
            new_sigma = Sigma

        # -1 corresponds to using the full empirical covariance i.e. alpha = 1
        elif rel_norm == -1:
            new_sigma = empirical
            sigma_distance = np.linalg.norm(new_sigma - Sigma, 'fro')/np.linalg.norm(Sigma, 'fro')
            alpha = 1

        else:

            alpha = 0

            step = 0.2
            change_dir = False
            Sigma_changed = None
            # do at most 1000 iterations (MUCH bigger than necessary usually)
            max_iter = 1000
            for iter in range(max_iter):
                
                
                if Sigma_changed is None:
                    new_sigma = alpha * empirical + (1-alpha) * Sigma
                else:
                    new_sigma = alpha * empirical + (1-alpha) * Sigma_changed
                sigma_distance = np.linalg.norm(new_sigma - Sigma, 'fro')/np.linalg.norm(Sigma, 'fro')

                # compute smalles eigenvalue to check PD
                min_eig = knockpy.utilities.calc_mineig(new_sigma)

                if abs(sigma_distance - rel_norm) <= tol and min_eig > 1e-4:
                    print(iter)
                    break
                else:
                    # if we are here because the distance isn't right yet but matrix is PD, change alpha
                    if min_eig > 1e-4:
                        # distance is too large -> reduce alpha
                        if sigma_distance > rel_norm:

                            change_dir = True

                            step = step/1.01 if change_dir else step * 1.01

                            alpha -= step

                            # if we go negative make alpha very big so we come from the other direction
                            if alpha <= 0:
                                alpha = 10*step
                        else:
                            step = step/1.01 if change_dir else step * 1.01

                            alpha += step
                    # if we are here because the matrix is not pd anymore make it pd again by adding the identity
                    else:
                        empirical += (1e-4 - min_eig) * np.eye(p)
                        Sigma_changed = Sigma_changed + (1e-4 - min_eig) * np.eye(p) if Sigma_changed is not None else Sigma + (1e-4 - min_eig) * np.eye(p)

                        # re-guess alpha based on the new covariances
                        sigma_distance = np.linalg.norm(alpha*empirical + (1-alpha) * Sigma_changed - Sigma, 'fro')/np.linalg.norm(Sigma, 'fro')
                        alpha = rel_norm/sigma_distance
                        # reset step and change dir
                        step = 0.2
                        change_dir = False
                        first_up = sigma_distance < rel_norm 

            else:
                raise Exception(f"couldn't get to the desired relative norm {rel_norm}, mean diag is {np.mean(np.diag(alpha*empirical + (1-alpha) * Sigma_changed - Sigma))}")


        Sigma = new_sigma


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
        

    #start the knockoff procedure
    kfilter = KnockoffFilter(
        ksampler="gaussian",
        fstat="spline"
    )

    # make selection for mlr_spline
    rejections_mlr_spline = kfilter.forward(
        X=X,
        y=y,
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {
            "y_dist" :"gaussian"}
    )

    #save the knockoffs to use for the other statistics
    Xk = kfilter.Xk

    # Check the number of discoveries we made
    tau_mlr_spline = kfilter.threshold
    W_mlr_spline = kfilter.W
    power_mlr_spline = np.dot(rejections_mlr_spline, beta != 0) / (beta != 0).sum()
    fdp_mlr_spline = np.dot(rejections_mlr_spline, beta == 0) / max(1,rejections_mlr_spline.sum())
    R_mlr_spline = lin_regression(X_tran, pairs, y, rejections_mlr_spline)


    ######################### mlr linear statistic #####################################
    mlr_lin_stat = mlr.MLR_Spikeslab()
    W_mlr_lin = mlr_lin_stat.fit(X = X, Xk = Xk, y = y, groups = None)
    tau_mlr_lin = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_lin, fdr = fdr, offset = 1)
    rejections_mlr_lin = (W_mlr_lin >= tau_mlr_lin).astype("float32")

    # Check the number of discoveries we made
    power_mlr_lin = np.dot(rejections_mlr_lin, beta != 0) / (beta != 0).sum()
    fdp_mlr_lin = np.dot(rejections_mlr_lin, beta == 0) / max(1,rejections_mlr_lin.sum())
    
    ############################## mlr sine #####################################
    mlr_sine = mlr.MLR_Spikeslab()
    W_mlr_sine = mlr_sine.fit(X = np.sin(X), Xk = np.sin(Xk), y = y, groups = None)
    tau_mlr_sine = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_sine, fdr = fdr, offset = 1)
    rejections_mlr_sine = (W_mlr_sine >= tau_mlr_sine).astype("float32")

    power_mlr_sine = np.dot(rejections_mlr_sine, beta != 0) / (beta != 0).sum()
    fdp_mlr_sine = np.dot(rejections_mlr_sine, beta == 0) / max(1,rejections_mlr_sine.sum())
    
    ############################## mlr cos #####################################
    mlr_cos = mlr.MLR_Spikeslab()
    W_mlr_cos = mlr_cos.fit(X = np.cos(X), Xk = np.cos(Xk), y = y, groups = None)
    tau_mlr_cos = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_cos, fdr = fdr, offset = 1)
    rejections_mlr_cos = (W_mlr_cos >= tau_mlr_cos).astype("float32")

    power_mlr_cos = np.dot(rejections_mlr_cos, beta != 0) / (beta != 0).sum()
    fdp_mlr_cos = np.dot(rejections_mlr_cos, beta == 0) / max(1,rejections_mlr_cos.sum())
    
    ############################## mlr square #####################################
    mlr_square = mlr.MLR_Spikeslab()
    W_mlr_square = mlr_square.fit(X = X**2, Xk = Xk**2, y = y, groups = None)
    tau_mlr_square = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_square, fdr = fdr, offset = 1)
    rejections_mlr_square = (W_mlr_square >= tau_mlr_square).astype("float32")

    power_mlr_square = np.dot(rejections_mlr_square, beta != 0) / (beta != 0).sum()
    fdp_mlr_square = np.dot(rejections_mlr_square, beta == 0) / max(1,rejections_mlr_square.sum())
    
    ############################## mlr cube #####################################
    mlr_cube = mlr.MLR_Spikeslab()
    W_mlr_cube = mlr_cube.fit(X = X**3, Xk = Xk**3, y = y, groups = None)
    tau_mlr_cube = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_cube, fdr = fdr, offset = 1)
    rejections_mlr_cube = (W_mlr_cube >= tau_mlr_cube).astype("float32")

    power_mlr_cube = np.dot(rejections_mlr_cube, beta != 0) / (beta != 0).sum()
    fdp_mlr_cube = np.dot(rejections_mlr_cube, beta == 0) / max(1,rejections_mlr_cube.sum())
    
    R_mlr, R_rand = transform_and_score(X = X, y = y, 
                                                       selection_mlr_spline = rejections_mlr_spline,
                                                       selection_linear = rejections_mlr_lin, 
                                                       selection_sine = rejections_mlr_sine, 
                                                       selection_cos = rejections_mlr_cos, 
                                                       selection_square = rejections_mlr_square,
                                                       selection_cube = rejections_mlr_cube)

    ############################## LCD ##########################################

    ######################### LCD linear statistic #####################################
    #start the knockoff procedure
    kfilter = KnockoffFilter(
        ksampler="gaussian",
        fstat="lasso"
    )

    # make selection for LCD
    rejections_LCD_lin = kfilter.forward(
        X=X,
        y=y,
        Xk = Xk,
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" :"gaussian"}
    )

    # Check the number of discoveries we made
    tau_LCD_lin = kfilter.threshold
    W_LCD_lin = kfilter.W
    power_LCD_lin = np.dot(rejections_LCD_lin, beta != 0) / (beta != 0).sum()
    fdp_LCD_lin = np.dot(rejections_LCD_lin, beta == 0) / max(1,rejections_LCD_lin.sum())
    
    ############################## LCD sine #####################################
    rejections_LCD_sine = kfilter.forward(
        X=np.sin(X),
        y=y,
        Xk = np.sin(Xk),
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" :"gaussian"}
    )

    # Check the number of discoveries we made
    tau_LCD_sine = kfilter.threshold
    W_LCD_sine = kfilter.W
    power_LCD_sine = np.dot(rejections_LCD_sine, beta != 0) / (beta != 0).sum()
    fdp_LCD_sine = np.dot(rejections_LCD_sine, beta == 0) / max(1,rejections_LCD_sine.sum())
    
    ############################## LCD cos #####################################
    rejections_LCD_cos = kfilter.forward(
        X=np.cos(X),
        y=y,
        Xk = np.cos(Xk),
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" :"gaussian"}
    )

    # Check the number of discoveries we made
    tau_LCD_cos = kfilter.threshold
    W_LCD_cos = kfilter.W
    power_LCD_cos = np.dot(rejections_LCD_cos, beta != 0) / (beta != 0).sum()
    fdp_LCD_cos = np.dot(rejections_LCD_cos, beta == 0) / max(1,rejections_LCD_cos.sum())

    ############################## LCD square #####################################
    rejections_LCD_square = kfilter.forward(
        X=X**2,
        y=y,
        Xk = Xk**2,
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" :"gaussian"}
    )

    # Check the number of discoveries we made
    tau_LCD_square = kfilter.threshold
    W_LCD_square = kfilter.W
    power_LCD_square = np.dot(rejections_LCD_square, beta != 0) / (beta != 0).sum()
    fdp_LCD_square = np.dot(rejections_LCD_square, beta == 0) / max(1,rejections_LCD_square.sum())
    
    ############################## LCD cube #####################################
    rejections_LCD_cube = kfilter.forward(
        X=X**3,
        y=y,
        Xk = Xk**3,
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" :"gaussian"}
    )

    # Check the number of discoveries we made
    tau_LCD_cube = kfilter.threshold
    W_LCD_cube = kfilter.W
    power_LCD_cube = np.dot(rejections_LCD_cube, beta != 0) / (beta != 0).sum()
    fdp_LCD_cube = np.dot(rejections_LCD_cube, beta == 0) / max(1,rejections_LCD_cube.sum())

    # get the R^2 results for LCD
    R_LCD, _ = transform_and_score(X = X, y = y, selection_mlr_spline = rejections_mlr_spline,
                                    selection_linear = rejections_LCD_lin, 
                                    selection_sine = rejections_LCD_sine, 
                                    selection_cos = rejections_LCD_cos, 
                                    selection_square = rejections_LCD_square,
                                    selection_cube = rejections_LCD_cube)

    # not with LCD and boost intersection
    model = LGBMRegressor(verbosity = -1, n_jobs=1)
    boost_stat = kstats.FeatureStatistic(model = model)
    W_boost = boost_stat.fit(X = X, Xk = Xk, y = y, groups = None) #note this uses swap importance statistic (go to definition for details and paper)
    tau_boost = kstats.data_dependent_threshhold(W_boost, fdr = fdr, offset = 1)
    rejections_boost = (W_boost >= tau_boost).astype("float32")

    power_boost = np.dot(rejections_boost, beta != 0) / (beta != 0).sum()
    fdp_boost = np.dot(rejections_boost, beta == 0) / max(1,rejections_boost.sum())

    R_boost, _ = transform_and_score_boost(X = X, y = y, selection_mlr = rejections_mlr_spline, selection_lcd = rejections_LCD_lin , selection_boost = rejections_boost)


    # return everything
    return {
    "power_mlr_spline": power_mlr_spline,
    "fdp_mlr_spline": fdp_mlr_spline,
    "rejections_mlr_spline": rejections_mlr_spline,
    "W_mlr_spline": W_mlr_spline,
    "tau_mlr_spline": tau_mlr_spline,
    "R_mlr_spline": R_mlr_spline,
    "power_mlr_lin": power_mlr_lin,
    "fdp_mlr_lin": fdp_mlr_lin,
    "rejections_mlr_lin": rejections_mlr_lin,
    "W_mlr_lin": W_mlr_lin,
    "tau_mlr_lin": tau_mlr_lin,

    "power_mlr_sine": power_mlr_sine,
    "fdp_mlr_sine": fdp_mlr_sine,
    "rejections_mlr_sine": rejections_mlr_sine,
    "W_mlr_sine": W_mlr_sine,
    "tau_mlr_sine": tau_mlr_sine,

    "power_mlr_cos": power_mlr_cos,
    "fdp_mlr_cos": fdp_mlr_cos,
    "rejections_mlr_cos": rejections_mlr_cos,
    "W_mlr_cos": W_mlr_cos,
    "tau_mlr_cos": tau_mlr_cos,

    "power_mlr_square": power_mlr_square,
    "fdp_mlr_square": fdp_mlr_square,
    "rejections_mlr_square": rejections_mlr_square,
    "W_mlr_square": W_mlr_square,
    "tau_mlr_square": tau_mlr_square,

    "power_mlr_cube": power_mlr_cube,
    "fdp_mlr_cube": fdp_mlr_cube,
    "rejections_mlr_cube": rejections_mlr_cube,
    "W_mlr_cube": W_mlr_cube,
    "tau_mlr_cube": tau_mlr_cube,

    "power_LCD_lin": power_LCD_lin,
    "fdp_LCD_lin": fdp_LCD_lin,
    "rejections_LCD_lin": rejections_LCD_lin,
    "W_LCD_lin": W_LCD_lin,
    "tau_LCD_lin": tau_LCD_lin,

    "power_LCD_sine": power_LCD_sine,
    "fdp_LCD_sine": fdp_LCD_sine,
    "rejections_LCD_sine": rejections_LCD_sine,
    "W_LCD_sine": W_LCD_sine,
    "tau_LCD_sine": tau_LCD_sine,

    "power_LCD_cos": power_LCD_cos,
    "fdp_LCD_cos": fdp_LCD_cos,
    "rejections_LCD_cos": rejections_LCD_cos,
    "W_LCD_cos": W_LCD_cos,
    "tau_LCD_cos": tau_LCD_cos,

    "power_LCD_square": power_LCD_square,
    "fdp_LCD_square": fdp_LCD_square,
    "rejections_LCD_square": rejections_LCD_square,
    "W_LCD_square": W_LCD_square,
    "tau_LCD_square": tau_LCD_square,

    "power_LCD_cube": power_LCD_cube,
    "fdp_LCD_cube": fdp_LCD_cube,
    "rejections_LCD_cube": rejections_LCD_cube,
    "W_LCD_cube": W_LCD_cube,
    "tau_LCD_cube": tau_LCD_cube,

    "power_boost": power_boost,
    "fdp_boost": fdp_boost,
    "rejections_boost": rejections_boost,
    "W_boost": W_boost,
    "tau_boost": tau_boost,

    "R_mlr": R_mlr,
    "R_LCD": R_LCD,
    "R_boost": R_boost,
    "R_rand": R_rand,

    "beta": beta,
    "var_transformation": var_transformation,
    "var_pairs": var_pairs,
    "Sigma_dist": sigma_distance if estimate_cov else 0,
    "alpha": alpha if estimate_cov else 0
}


def safe_simulation_iteration(i, n, p, Sigma, n_nonnull, beta, transformations = None, 
                              n_pairs = 0, magnitude = 1.5, disjoint = False, fdr = 0.1, 
                              max_attempts = 10, estimate_cov = False, rel_norm = 0, x_t = False):
    """
    runs the simulation iteration max_attempts times if there is the known error in the hope that in one of the tries the error doesn't happen
    """
    for attempt in range(max_attempts):
        try:
            return simulation_iteration(i, n = n, p = p, Sigma = Sigma, n_nonnull = n_nonnull, magnitude = magnitude,
                                         beta = beta, transformations=transformations, n_pairs=n_pairs, fdr=fdr,
                                         estimate_cov=estimate_cov, rel_norm = rel_norm, x_t = x_t)
        except (RuntimeError, Exception) as e:
            if "dpotrf" not in str(e) and "relative norm" not in str(e):
                print(f"skipping {i}, {transformations}, n pairs {n_pairs}, desired norm {rel_norm} because of other error: {e}")
                raise
            if attempt == max_attempts - 1:
                print(f"skipping {i}, {transformations}, n pairs {n_pairs}, desired norm {rel_norm} because of: {e}")
                raise RuntimeError(f"got {e}, {max_attempts} times. Skipping")
            else:
                print(f"trying again for the {attempt} time for {i}, {transformations}, n pairs {n_pairs}, desired norm {rel_norm} because {e}")



def lin_regression(X_tran, pairs, y, selection):
    """
    get the R^2 of a linear regression where we assume the variable transformations to be known
    and only use the selected variables
    """
    # return 0 if no features were selected
    if np.sum(selection) == 0:
        return 0
    
    else:
        cols_to_keep = list(np.where(selection.astype(bool))[0])
        interaction_cols = []

        if pairs is not None:
            for pair in pairs:
                if selection[pair[0]] == 1 and selection[pair[1]] == 1:
                    x_new = (X_tran[:, pair[0]] * X_tran[:, pair[1]]).reshape(-1, 1)
                    interaction_cols.append(x_new)
                    cols_to_keep.remove(pair[0])
                    cols_to_keep.remove(pair[1])

        X_tran_selected = X_tran[:, cols_to_keep]

        if interaction_cols:
            X_tran_selected = np.hstack([X_tran_selected] + interaction_cols)

        reg = LinearRegression().fit(X_tran_selected, y)
        return reg.score(X_tran_selected, y) 
    
def transform_and_score(X, y, selection_mlr_spline, selection_linear, selection_sine, selection_cos, selection_square, selection_cube):
# probabilities are use the ones from sim
    tran_funcs = {
        "sin": np.sin, "cos": np.cos, "square": np.square,
        "cube": lambda x: x**3, "lin": lambda x: x,
    }
    labels = ["lin", "sin", "cos", "square", "cube"]

    if np.sum(selection_mlr_spline) == 0:
        return 0, 0

    rand_best_score = 0
    educated_best_score = 0

    selections = np.vstack([selection_linear, selection_sine, selection_cos, selection_square, selection_cube]) * selection_mlr_spline

    cols_to_keep = np.where(selection_mlr_spline.astype(bool))[0]   # keep as array, sorted
    n_kept = len(cols_to_keep)
    
    for _ in range(5):
        # random transformations, one per kept column (reduced order)
        rand_trans = np.random.choice(labels, size=n_kept, replace=True)

        # educated = random, then overwrite the intersection columns for mlr_spline mlr intersection
        final = rand_trans.copy()
        
        pos = 0
        for pos, col in enumerate(cols_to_keep):
            w = selections[:, col].astype(float)    
            s = w.sum()
            if s == 0:
                continue                              # no info keep the random label
            final[pos] = np.random.choice(labels, p=w / s)

        def build(trans):
            Xsub = X[:, cols_to_keep].astype(float)
            out = np.empty_like(Xsub)                   # now float
            for tran, func in tran_funcs.items():
                cols = np.where(trans == tran)[0]       # reduced indices, consistent
                if len(cols) > 0:
                    out[:, cols] = func(Xsub[:, cols])
            return out

        X_educated = build(final)
        X_random = build(rand_trans)

        reg_educated = LinearRegression().fit(X_educated, y)
        reg_random = LinearRegression().fit(X_random, y)

        educated_score = reg_educated.score(X_educated, y)
        rand_score = reg_random.score(X_random, y)

        if  educated_score > educated_best_score:
            educated_best_score = educated_score
        if rand_score > rand_best_score:
            rand_best_score = rand_score

    # return reg_educated.score(X_educated, y), reg_random.score(X_random, y)
    return educated_best_score, rand_best_score

def transform_and_score_boost(X, y, selection_mlr, selection_lcd, selection_boost):
# probabilities are use the ones from sim
    tran_funcs = {
        "sin": np.sin, "cos": np.cos, "square": np.square,
        "cube": lambda x: x**3, "lin": lambda x: x,
    }
    labels = ["lin", "sin", "cos", "square", "cube"]

    if np.sum(selection_mlr) == 0:
        return 0, 0

    rand_best_score = 0
    educated_best_score = 0
    for i in range(5):
        cols_to_keep = np.where(selection_mlr.astype(bool))[0]   # keep as array, sorted
        n_kept = len(cols_to_keep)

        # random transformations, one per kept column (reduced order)
        rand_trans = np.random.choice(labels, size=n_kept, replace=True)

        # educated = random, then overwrite the intersection columns for lcd mlr intersection
        final = rand_trans.copy()
        intersec = np.where((selection_mlr * selection_lcd).astype(bool))[0]
        probs = [0.283, 0.159, 0.002, 0.007, 0.549]
        probs = probs/np.sum(probs)
        prop_trans = np.random.choice(labels, size=len(intersec), replace=True, p=probs)
        pos = np.searchsorted(cols_to_keep, intersec)   # original idx -> reduced position
        final[pos] = prop_trans

        # now for mlr boost without lcd
        intersec = np.where((selection_mlr * selection_boost * abs(selection_lcd-1)).astype(bool))[0]
        probs = [0.069, 0.071, 0.053, 0.560, 0.245]
        probs = probs/np.sum(probs)
        prop_trans = np.random.choice(labels, size=len(intersec), replace=True, p=probs)
        pos = np.searchsorted(cols_to_keep, intersec)   # original idx -> reduced position
        final[pos] = prop_trans

        def build(trans):
            Xsub = X[:, cols_to_keep].astype(float)
            out = np.empty_like(Xsub)                   # now float
            for tran, func in tran_funcs.items():
                cols = np.where(trans == tran)[0]       # reduced indices, consistent
                if len(cols) > 0:
                    out[:, cols] = func(Xsub[:, cols])
            return out

        X_educated = build(final)
        X_random = build(rand_trans)

        reg_educated = LinearRegression().fit(X_educated, y)
        reg_random = LinearRegression().fit(X_random, y)

        educated_score = reg_educated.score(X_educated, y)
        rand_score = reg_random.score(X_random, y)

        if  educated_score > educated_best_score:
            educated_best_score = educated_score
        if rand_score > rand_best_score:
            rand_best_score = rand_score

    # return reg_educated.score(X_educated, y), reg_random.score(X_random, y)
    return educated_best_score, rand_best_score



def get_results_learn(sim_name,
                n,
                p, 
                n_nonnull: int = 30,
                magnitude: float = 1.5,
                cov_structure: str = "", 
                rho: float = 0.5,
                Sigma = None,
                beta = None,
                transformations: dict = None, 
                n_pairs: int = 0, 
                disjoint: bool = False, 
                n_runs: int = 30, 
                n_jobs: int = 6,
                estimate_cov: bool = False,
                rel_norm: float = 0.0,
                x_t: bool = False):
    """
    runs the simulation in parallel and save the results

    transformations: dict
            a dictionary describing the transformation that should be made to X, where the key is the transformation
            and the element the number of columns that should have that transformation
    n_pairs: int
            the number of interaction terms there should be
            Note theat n_pairs = 10 will lead to 20 variables being involved in interaction terms
    disjoint: bool
            if both transformations and n_pairs are given, should transformed variables be used in the pairs
    """
    start = time.time()
    np.random.seed(123)

    if Sigma is None:
        # set as default but only if Sigma is None
        if cov_structure == "":
            cov_structure = "AR"
        #create Sigma
        if cov_structure == "AR":
            Sigma = knockpy.dgp.AR1(p=p, rho=rho)  # Stationary AR1 process with correlation 0.5
    # for the simulation summary
    else:
        if cov_structure == "":
            cov_structure = "Sigma given"
            rho = None

    if estimate_cov:
        cov_structure += "estimated"

    
        
    #run the simulation
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(safe_simulation_iteration)(i, n=n, p=p, Sigma=Sigma, n_nonnull = n_nonnull, magnitude = magnitude,
                                           beta=beta, n_pairs = n_pairs, transformations = transformations,
                                           estimate_cov = estimate_cov, rel_norm = rel_norm, x_t = x_t) 
        for i in range(n_runs)
    )
    results = list(tqdm(results, total=n_runs))

    #save results
    # transposes a list of result-dicts into a dict of lists, one per key
    saved = {key: [r[key] for r in results] for key in results[0]}

    #save all results
    tran_name = ""
    if transformations is not None:
        tran_name += "_".join(str(k) for k in transformations.keys())
    if n_pairs != 0:
        tran_name += f"_pairs_{n_pairs}"
    if estimate_cov:
        tran_name += f"_estimated_{rel_norm}"
    if x_t:
        tran_name += "_t_distr"

    # regression results
    df = pd.DataFrame({
        "R_mlr_spline": np.mean(saved["R_mlr_spline"]),
        "R_mlr_spline_sd": np.std(saved["R_mlr_spline"]),
        "R_mlr": np.mean(saved["R_mlr"]),
        "R_mlr_sd": np.std(saved["R_mlr"]),
        "R_LCD": np.mean(saved["R_LCD"]),
        "R_LCD_sd": np.std(saved["R_LCD"]),
        "R_boost": np.mean(saved["R_boost"]),
        "R_boost_sd": np.std(saved["R_boost"]),
        "R_rand": np.mean(saved["R_rand"]),
        "R_rand_sd": np.std(saved["R_rand"])
    }, index=[0])
    folder = f"/home/lars/code/results/R_squared/regression/{sim_name}"
    os.makedirs(folder, exist_ok = True)
    df.to_csv(f"{folder}/{sim_name}_reg_improved_rep_{tran_name}.csv")
    

    # the methods actually present in the results dict
    trans   = ["lin", "sine", "cos", "square", "cube"]
    methods = ["mlr_spline"] + [f"mlr_{t}" for t in trans] + [f"LCD_{t}" for t in trans] + ["boost"]


    # --- power / FDR table ---
    # only mlr_spline has a per-rep R2; map mlr_* -> R_mlr, LCD_* -> R_LCD
    def r2_for(m):
        if m == "mlr_spline":   return saved["R_mlr_spline"]
        if m.startswith("mlr_"): return saved["R_mlr"]
        return saved["R_LCD"]

    df_power = pd.DataFrame({
        "method":       methods,
        "power":        [np.mean(saved[f"power_{m}"]) for m in methods],
        "power_sd":     [np.std(saved[f"power_{m}"])  for m in methods],
        "FDR":          [np.mean(saved[f"fdp_{m}"])   for m in methods],
        "FDR_sd":       [np.std(saved[f"fdp_{m}"])    for m in methods],
        "mean R2":      [np.mean(r2_for(m))           for m in methods],
        "sd R2":        [np.std(r2_for(m))            for m in methods]
    })
    folder = f"/home/lars/code/results/R_squared/power_fdr/{sim_name}"
    os.makedirs(folder, exist_ok=True)
    df_power.to_csv(f"{folder}/{sim_name}_power_results_{tran_name}.csv")

    # --- all selections (rows = features, cols = block x rep) ---
    n_cols = len(saved["rejections_mlr_spline"])   # number of reps

    sel_data = [saved["beta"], saved["var_transformation"], saved["var_pairs"]]
    sel_cols = ([f"true beta{i+1}"       for i in range(n_cols)] +
                [f"transformation{i+1}"  for i in range(n_cols)] +
                [f"interacts_with{i+1}"  for i in range(n_cols)])
    for m in methods:
        sel_data.append(saved[f"rejections_{m}"])
        sel_cols += [f"{m}{i+1}" for i in range(n_cols)]

    df_all_selections = pd.DataFrame(np.vstack(sel_data).T, columns=sel_cols)
    folder = f"/home/lars/code/results/R_squared/all_selections/{sim_name}"
    os.makedirs(folder, exist_ok=True)
    df_all_selections.to_csv(f"{folder}/{sim_name}_selections_{tran_name}.csv")

    # --- W statistics (same layout, with a threshold row on top) ---
    W_data = [saved["beta"], saved["var_transformation"], saved["var_pairs"]]
    W_cols = ([f"true beta{i+1}"      for i in range(n_cols)] +
              [f"transformation{i+1}" for i in range(n_cols)] +
              [f"interacts_with{i+1}" for i in range(n_cols)])
    for m in methods:
        W_data.append(saved[f"W_{m}"])
        W_cols += [f"{m}{i+1}" for i in range(n_cols)]

    df_W = pd.DataFrame(np.vstack(W_data).T, columns=W_cols)

    # thresholds: None for the 3 metadata blocks, then tau per method/rep
    tau_concat = []
    for m in methods:
        tau_concat += list(saved[f"tau_{m}"])
    new_row = pd.DataFrame([[None] * (3 * n_cols) + tau_concat], columns=df_W.columns)
    df_W = pd.concat([new_row, df_W], ignore_index=False)

    folder = f"/home/lars/code/results/R_squared/all_W/{sim_name}"
    os.makedirs(folder, exist_ok=True)
    df_W.to_csv(f"{folder}/{sim_name}_W_{tran_name}.csv")

    # --- simulation summary (unchanged) ---
    # simulation_summary = pd.DataFrame({
    #     "sim_name": f"{sim_name}_{tran_name}",
    #     "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    #     "n": n, "p": p, "n_nonnull": n_nonnull,
    #     "cov_stucture": cov_structure, "rho": rho,
    #     "n_pairs": n_pairs, "n_runs": n_runs,
    #     "lin":    transformations.get("lin", 0),
    #     "sin":    transformations.get("sin", 0),
    #     "cos":    transformations.get("cos", 0),
    #     "square": transformations.get("square", 0),
    #     "cube":   transformations.get("cube", 0),
    #     "rel_norm": rel_norm,
    # }, index=[0])
    # folder = "/home/lars/code/results"
    # os.makedirs(folder, exist_ok=True)
    # simulation_summary.to_csv(f"{folder}/summaries.csv",
    #                           mode='a',
    #                           header=not os.path.exists(f"{folder}/summaries.csv"))

    end = time.time()
    print(f"finished in {end - start}")