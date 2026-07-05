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

def simulation_iteration(i, n, p, Sigma, n_nonnull, beta, transformations = None, n_pairs = 0, magnitude = 1.5, disjoint = False, fdr = 0.1,
                         estimate_cov = False, rel_norm = 0, shape = 6, scale = 24.5, x_t = False):
    """
    Runs one full simulation iteration: samples data, (optionally) misspecifies the
    covariance matrix, generates the response, and applies the knockoff filter with
    five different feature statistics (LCD, MLR linear, MLR spline, DeepPINK, LightGBM).

    Parameters
    ----------
    i: int
        the number of the iteration (used only for logging)
    n: int
        the number of observations that should be drawn
    p: int
        the number of variables that should be used (if Sigma is given this must correspond to the dimensions of Sigma)
    Sigma: np.ndarray
        the covariance matrix used to sample the data X
    n_nonnull: int
        the number of nonnull variables
    beta: None, ["random"] or an np.ndarray
        if None a sparse coefficient vector is created with n_nonnull nonnull variables and coefficient size = magnitude
        if ["random"] coefficient magnitudes are drawn from uniform 1,2
        if np.ndarray the array is used as the coefficient vector and n_nonnull is overwritten by the number of nonnull entries in the vector
    transformations: dict or None
        dictionary mapping a transformation name ("lin", "sin", "cos", "square", "cube")
        to the number of columns that should receive that transformation; columns are
        assigned via a random permutation. If None, all variables stay linear.
    n_pairs: int
        the number of interaction pairs to add to the response (n_pairs = 10 involves 20 variables)
    magnitude: float
        coefficient size used when beta is None
    disjoint: bool
        if True, interaction pairs are only built from nonnull variables that were not transformed
    fdr: float
        the nominal false discovery rate for the knockoff filter
    estimate_cov: bool
        should the knockoffs be constructed with a (partially) estimated covariance matrix
    rel_norm: float
        desired relative Frobenius distance between the used and the true covariance
        (0 = use the true Sigma, -1 = use the full Ledoit-Wolf estimate, otherwise a
        convex combination is searched that reaches this distance)
    shape: float
        the shape parameter for sampling magnitudes (currently unused)
    scale: float
        the scale parameter for sampling magnitudes (currently unused)
    x_t: bool
        should X be sampled from a t-distribution with df=5 (if False from a normal)

    Returns
    -------
    dict
        power, FDP, rejections, W statistics, thresholds and post-selection R^2 for each
        of the five methods, plus beta, the per-variable transformations/pairs, the
        realized covariance distance and mixing weight alpha.
    """
    if beta is None:
        # Create random sparse coefficients
        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=n_nonnull/p, coeff_size=magnitude)
    elif "random" in beta:
        beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=n_nonnull/p, coeff_size=1.0)
        # magnitudes = invgamma.rvs(a= shape, scale= scale, size=n_nonnull)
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
        fstat="lasso"
    )

    # make selection for LCD
    rejections_LCD = kfilter.forward(
        X=X,
        y=y,
        Sigma=Sigma,
        fdr=fdr, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" :"gaussian"}
    )

    #save the knockoffs to use for the other statistics
    Xk = kfilter.Xk

    # Check the number of discoveries we made
    tau_LCD = kfilter.threshold
    W_LCD = kfilter.W
    power_LCD = np.dot(rejections_LCD, beta != 0) / (beta != 0).sum()
    fdp_LCD = np.dot(rejections_LCD, beta == 0) / max(1,rejections_LCD.sum())
    R_LCD = lin_regression(X_tran, pairs, y, rejections_LCD)


    ######################### mlr linear statistic #####################################
    mlr_lin_stat = mlr.MLR_Spikeslab()
    W_mlr_lin = mlr_lin_stat.fit(X = X, Xk = Xk, y = y, groups = None)
    tau_mlr_lin = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_lin, fdr = fdr, offset = 1)
    rejections_mlr_lin = (W_mlr_lin >= tau_mlr_lin).astype("float32")

    # Check the number of discoveries we made
    power_mlr_lin = np.dot(rejections_mlr_lin, beta != 0) / (beta != 0).sum()
    fdp_mlr_lin = np.dot(rejections_mlr_lin, beta == 0) / max(1,rejections_mlr_lin.sum())
    R_mlr_lin = lin_regression(X_tran, pairs, y, rejections_mlr_lin)

    ############################## mlr spline #####################################
    mlr_spline_stat = mlr.MLR_Spikeslab_Splines()
    W_mlr_spline = mlr_spline_stat.fit(X = X, Xk = Xk, y = y, groups = None)
    tau_mlr_spline = knockpy.knockoff_stats.data_dependent_threshhold(W_mlr_spline, fdr = fdr, offset = 1)
    rejections_mlr_spline = (W_mlr_spline >= tau_mlr_spline).astype("float32")

    power_mlr_spline = np.dot(rejections_mlr_spline, beta != 0) / (beta != 0).sum()
    fdp_mlr_spline = np.dot(rejections_mlr_spline, beta == 0) / max(1,rejections_mlr_spline.sum())
    R_mlr_spline = lin_regression(X_tran, pairs, y, rejections_mlr_spline)

    ############################## DeepPINK #######################################
    pink_stat = kstats.DeepPinkStatistic()
    W_pink = pink_stat.fit(X = X, Xk = Xk, y = y, groups = None)
    tau_pink = knockpy.knockoff_stats.data_dependent_threshhold(W_pink, fdr = fdr, offset = 1)
    rejections_pink = (W_pink >= tau_pink).astype("float32")

    power_pink = np.dot(rejections_pink, beta != 0) / (beta != 0).sum()
    fdp_pink = np.dot(rejections_pink, beta == 0) / max(1,rejections_pink.sum())
    R_pink = lin_regression(X_tran, pairs, y, rejections_pink)

    ############################## LightGBM #######################################
    model = LGBMRegressor(verbosity = -1, n_jobs=1)
    boost_stat = kstats.FeatureStatistic(model = model)
    W_boost = boost_stat.fit(X = X, Xk = Xk, y = y, groups = None) #note this uses swap importance statistic (go to definition for details and paper)
    tau_boost = kstats.data_dependent_threshhold(W_boost, fdr = fdr, offset = 1)
    rejections_boost = (W_boost >= tau_boost).astype("float32")

    power_boost = np.dot(rejections_boost, beta != 0) / (beta != 0).sum()
    fdp_boost = np.dot(rejections_boost, beta == 0) / max(1,rejections_boost.sum())
    R_boost = lin_regression(X_tran, pairs, y, rejections_boost)

    R_mlr_lcd, R_mlr_rand = transform_and_score(X = X, y = y, selection_mlr = rejections_mlr_spline, selection_lcd = rejections_LCD, selection_boost = rejections_boost)

    # return everything
    return {
    "power_LCD": power_LCD,
    "fdp_LCD": fdp_LCD,
    "rejections_LCD": rejections_LCD,
    "W_LCD": W_LCD,
    "tau_LCD": tau_LCD,
    "R_LCD": R_LCD,
    "power_mlr_lin": power_mlr_lin,
    "fdp_mlr_lin": fdp_mlr_lin,
    "rejections_mlr_lin": rejections_mlr_lin,
    "W_mlr_lin": W_mlr_lin,
    "tau_mlr_lin": tau_mlr_lin,
    "R_mlr_lin": R_mlr_lin,
    "power_mlr_spline": power_mlr_spline,
    "fdp_mlr_spline": fdp_mlr_spline,
    "rejections_mlr_spline": rejections_mlr_spline,
    "W_mlr_spline": W_mlr_spline,
    "tau_mlr_spline": tau_mlr_spline,
    "R_mlr_spline": R_mlr_spline,
    "power_pink": power_pink,
    "fdp_pink": fdp_pink,
    "rejections_pink": rejections_pink,
    "tau_pink": tau_pink,
    "W_pink": W_pink,
    "R_pink": R_pink,
    "power_boost": power_boost,
    "fdp_boost": fdp_boost,
    "rejections_boost": rejections_boost,
    "W_boost": W_boost,
    "tau_boost": tau_boost,
    "R_boost": R_boost,
    "beta": beta,
    "var_transformation": var_transformation,
    "var_pairs": var_pairs,
    "R_mlr_lcd": R_mlr_lcd,
    "R_mlr_random": R_mlr_rand,
    "Sigma_dist": sigma_distance if estimate_cov else 0,
    "alpha": alpha if estimate_cov else 0
}


def safe_simulation_iteration(i, n, p, Sigma, n_nonnull, beta, transformations = None, 
                              n_pairs = 0, magnitude = 1.5, disjoint = False, fdr = 0.1, 
                              max_attempts = 10, estimate_cov = False, rel_norm = 0, x_t = False):
    """
    Wrapper around simulation_iteration that retries up to max_attempts times when a
    known, random numerical error occurs ("dpotrf" Cholesky failures or failure to reach
    the desired relative norm), in the hope that a rerun with new random data succeeds.

    Parameters
    ----------
    Same as simulation_iteration, plus:
    max_attempts: int
        maximum number of retries for the known errors before giving up

    Returns
    -------
    dict
        the result dictionary of the first successful simulation_iteration call

    Raises
    ------
    RuntimeError
        if the known error occurs max_attempts times in a row
    Exception
        any unknown error is re-raised immediately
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
    Get the R^2 of a linear regression where the variable transformations are assumed
    to be known (oracle) and only the selected variables are used. If both members of an
    interaction pair are selected, their product is used instead of the two main effects.

    Parameters
    ----------
    X_tran: np.ndarray
        the transformed design matrix (n x p)
    pairs: np.ndarray or None
        array of interaction pairs (each row two column indices), or None if there are none
    y: np.ndarray
        the response vector
    selection: np.ndarray
        binary vector of length p indicating which variables were selected

    Returns
    -------
    float
        the in-sample R^2 of the fitted linear regression (0 if nothing was selected)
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
    
def transform_and_score(X, y, selection_mlr, selection_lcd, selection_boost):
    """
    Compares an "educated" guess of the variable transformations against a purely random
    guess, using only variables selected by MLR. For variables also selected by LCD (or by
    boosting but not LCD), transformations are drawn from empirical probabilities observed
    in earlier simulations; the remaining variables get uniformly random transformations.
    Both guesses are evaluated 5 times by the R^2 of a linear regression on the transformed
    selected columns, and the best score of each is kept.

    Parameters
    ----------
    X: np.ndarray
        the untransformed design matrix (n x p)
    y: np.ndarray
        the response vector
    selection_mlr: np.ndarray
        binary selection vector of the MLR (spline) statistic; defines which columns are used
    selection_lcd: np.ndarray
        binary selection vector of the LCD statistic
    selection_boost: np.ndarray
        binary selection vector of the boosting statistic

    Returns
    -------
    (float, float)
        best educated R^2 and best random R^2 over the 5 draws (0, 0 if MLR selected nothing)
    """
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


def get_results(sim_name,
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
                n_runs: int = 30, 
                n_jobs: int = 6,
                estimate_cov: bool = False,
                rel_norm: float = 0.0,
                x_t: bool = False):
    """
    Runs the simulation (safe_simulation_iteration) n_runs times in parallel and saves
    the aggregated results (power/FDR table, all selections, all W statistics with
    thresholds, regression R^2 comparison and a simulation summary) as CSV files.

    Parameters
    ----------
    sim_name: str
        name of the simulation, used for the output folders and file names
    n: int
        the number of observations per run
    p: int
        the number of variables
    n_nonnull: int
        the number of nonnull variables
    magnitude: float
        coefficient size used when beta is None
    cov_structure: str
        label of the covariance structure; if Sigma is None and this is "" or "AR",
        an AR(1) covariance with correlation rho is created
    rho: float
        the AR(1) correlation used when Sigma is created here
    Sigma: np.ndarray or None
        the covariance matrix; if None it is created according to cov_structure
    beta: None, ["random"] or np.ndarray
        coefficient specification, see simulation_iteration
    transformations: dict
            a dictionary describing the transformation that should be made to X, where the key is the transformation
            and the element the number of columns that should have that transformation
    n_pairs: int
            the number of interaction terms there should be
            Note that n_pairs = 10 will lead to 20 variables being involved in interaction terms
    n_runs: int
        the number of simulation repetitions
    n_jobs: int
        the number of parallel jobs
    estimate_cov: bool
        should the knockoffs use a (partially) estimated covariance matrix
    rel_norm: float
        desired relative distance of the used covariance to the truth (see simulation_iteration)
    x_t: bool
        should X be sampled from a t-distribution

    Returns
    -------
    None
        all results are written to CSV files under /home/lars/code/results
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
    powers_LCD = [r["power_LCD"] for r in results]
    fdps_LCD = [r["fdp_LCD"] for r in results]
    rejections_LCD = [r["rejections_LCD"] for r in results]
    W_LCD = [r["W_LCD"] for r in results]
    tau_LCD = [r["tau_LCD"] for r in results]
    R_LCD = [r["R_LCD"] for r in results]

    powers_mlr_lin = [r["power_mlr_lin"] for r in results]
    fdps_mlr_lin = [r["fdp_mlr_lin"] for r in results]
    rejections_mlr_lin = [r["rejections_mlr_lin"] for r in results]
    W_mlr_lin = [r["W_mlr_lin"] for r in results]
    tau_mlr_lin = [r["tau_mlr_lin"] for r in results]
    R_mlr_lin = [r["R_mlr_lin"] for r in results]

    powers_mlr_spline = [r["power_mlr_spline"] for r in results]
    fdps_mlr_spline = [r["fdp_mlr_spline"] for r in results]
    rejections_mlr_spline = [r["rejections_mlr_spline"] for r in results]
    W_mlr_spline = [r["W_mlr_spline"] for r in results]
    tau_mlr_spline = [r["tau_mlr_spline"] for r in results]
    R_mlr_spline = [r["R_mlr_spline"] for r in results]

    powers_pink = [r["power_pink"] for r in results]
    fdps_pink = [r["fdp_pink"] for r in results]
    rejections_pink = [r["rejections_pink"] for r in results]
    W_pink = [r["W_pink"] for r in results]
    tau_pink = [r["tau_pink"] for r in results]
    R_pink = [r["R_pink"] for r in results]

    powers_boost = [r["power_boost"] for r in results]
    fdps_boost = [r["fdp_boost"] for r in results]
    rejections_boost = [r["rejections_boost"] for r in results]
    W_boost = [r["W_boost"] for r in results]
    tau_boost = [r["tau_boost"] for r in results]
    R_boost = [r["R_boost"] for r in results]

    betas = [r["beta"] for r in results]
    var_transformation = [r["var_transformation"] for r in results]
    var_pairs = [r["var_pairs"] for r in results]


    R_mlr_lcd = [r["R_mlr_lcd"] for r in results]
    R_mlr_rand = [r["R_mlr_random"] for r in results]

    sigma_dist = [r["Sigma_dist"] for r in results]
    alphas = [r["alpha"] for r in results]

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

    # preliminary regression results
    df = pd.DataFrame({
        "R_mlr_lcd": R_mlr_lcd,
        "R_mlr_rand": R_mlr_rand
    })
    folder = f"/home/lars/code/results/regression/{sim_name}"
    os.makedirs(folder, exist_ok = True)
    df.to_csv(f"{folder}/{sim_name}_reg_improved_rep_{tran_name}.csv")
    

    df_power = pd.DataFrame({
        "method": ["LCD", "mlr linear", "mlr splines",  "DeepPINK", "Boost"],
        "power": [np.mean(powers_LCD), np.mean(powers_mlr_lin), np.mean(powers_mlr_spline), np.mean(powers_pink), np.mean(powers_boost)],
        "power_sd": [np.std(powers_LCD), np.std(powers_mlr_lin), np.std(powers_mlr_spline), np.std(powers_pink), np.std(powers_boost)],
        "FDR": [np.mean(fdps_LCD), np.mean(fdps_mlr_lin), np.mean(fdps_mlr_spline), np.mean(fdps_pink), np.mean(fdps_boost)],
        "FDR_sd": [np.std(fdps_LCD), np.std(fdps_mlr_lin), np.std(fdps_mlr_spline), np.std(fdps_pink), np.std(fdps_boost)],
        "mean R2": [np.mean(R_LCD), np.mean(R_mlr_lin), np.mean(R_mlr_spline), np.mean(R_pink), np.mean(R_boost)],
        "sd R2": [np.std(R_LCD), np.std(R_mlr_lin), np.std(R_mlr_spline), np.std(R_pink), np.std(R_boost)],
        "frob norm": [np.mean(sigma_dist)] * 5,
        "frob norm sd": [np.std(sigma_dist)] * 5,
        "alpha": [np.mean(alphas)] * 5,
        "alpha sd": [np.std(alphas)] * 5
    })

    folder = f"/home/lars/code/results/power_fdr/{sim_name}"
    os.makedirs(folder, exist_ok = True)
    df_power.to_csv(f"{folder}/{sim_name}_power_results_{tran_name}.csv")

    n_cols = len(rejections_LCD)

    df_all_selections = pd.DataFrame(
        np.vstack([betas, var_transformation, var_pairs, rejections_LCD, rejections_mlr_lin, rejections_mlr_spline, rejections_pink, rejections_boost]).T,
        columns = [f"true beta{i+1}" for i in range(n_cols)] +
                [f"transformation{i+1}" for i in range(n_cols)] +
                [f"interacts_with{i+1}" for i in range(n_cols)] +
                [f"lcd{i+1}" for i in range(n_cols)] +
                [f"mlr_lin{i+1}" for i in range(n_cols)] +
                [f"mlr_spline{i+1}" for i in range(n_cols)] +
                [f"pink{i+1}" for i in range(n_cols)] +
                [f"boost{i+1}" for i in range(n_cols)]
    )

    folder = f"/home/lars/code/results/all_selections/{sim_name}"
    os.makedirs(folder, exist_ok = True)
    df_all_selections.to_csv(f"{folder}/{sim_name}_selections_{tran_name}.csv")


    df_W = pd.DataFrame(
        np.vstack([betas, var_transformation, var_pairs, W_LCD, W_mlr_lin, W_mlr_spline, W_pink, W_boost]).T,
        columns = [f"true beta{i+1}" for i in range(n_cols)] +
                [f"transformation{i+1}" for i in range(n_cols)] +
                [f"interacts_with{i+1}" for i in range(n_cols)] +
                [f"lcd{i+1}" for i in range(n_cols)] +
                [f"mlr_lin{i+1}" for i in range(n_cols)] +
                [f"mlr_spline{i+1}" for i in range(n_cols)] +
                [f"pink{i+1}" for i in range(n_cols)] + 
                [f"boost{i+1}" for i in range(n_cols)]
    )

    #add the thresholds in the first row
    new_row = pd.DataFrame([[None]*3*n_cols + tau_LCD + tau_mlr_lin + tau_mlr_spline + tau_pink + tau_boost], columns=df_W.columns)
    df_W = pd.concat([new_row, df_W], ignore_index=False)


    folder = f"/home/lars/code/results/all_W/{sim_name}"
    os.makedirs(folder, exist_ok = True)
    df_W.to_csv(f"{folder}/{sim_name}_W_{tran_name}.csv")

    simulation_summary = pd.DataFrame({
        "sim_name": f"{sim_name}_{tran_name}",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n": n,
        "p": p,
        "n_nonnull": n_nonnull,
        "cov_stucture": cov_structure,
        "rho": rho,
        "n_pairs": n_pairs,
        "n_runs" : n_runs,
        "lin": transformations.get("lin", 0),
        "sin": transformations.get("sin", 0),
        "cos": transformations.get("cos", 0),
        "square": transformations.get("square", 0),
        "cube": transformations.get("cube", 0),
        "rel_norm": rel_norm
        },
        index  = [0])
    
    folder = f"/home/lars/code/results"
    os.makedirs(folder, exist_ok = True)
    simulation_summary.to_csv(f"{folder}/summaries.csv",
                mode='a', 
                header=not os.path.exists(f"{folder}/summaries.csv"))

    end = time.time()
    print(f"finished in {end - start}")