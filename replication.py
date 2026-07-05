import numpy as np
import knockpy
import warnings
from scipy.special import expit
from knockpy import KnockoffFilter
from sklearn.covariance import GraphicalLassoCV
from scipy.special import expit
import numpy as np
import knockpy
import warnings
from knockpy import KnockoffFilter, mlr
from knockpy import knockoff_stats as kstats
import time
from tqdm import tqdm
import os
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from collections import Counter
from scipy.stats import multivariate_t, invgamma
import time
# ignore warnings about feature names from lightGBM as they don't matter
warnings.filterwarnings("ignore", message="X does not have valid feature names")

def replication_iter(emp_cov, Sigma):
    """
    Runs one iteration of the replication study (high-dimensional logistic setting,
    n = 800, p = 1500): samples X from the given covariance, generates a binary response
    from a sparse logistic model, builds the knockoff covariance according to emp_cov,
    and runs the knockoff filter with a lasso coefficient-difference (LCD) statistic
    using standardized knockoffs.

    Parameters
    ----------
    emp_cov: float or int
        controls the covariance used for the knockoffs:
        -1 -> estimate via GraphicalLassoCV (correlation structure rescaled by 1/n),
         0 -> use the true Sigma,
         1 -> only compute and return the relative norm of the empirical covariance
              (no knockoff run, power/fdp returned as 0),
        any other value in (0, 1) -> convex combination
        emp_cov * empirical + (1 - emp_cov) * Sigma

    Sigma: np.ndarray
        the true covariance matrix used to sample X

    Returns
    -------
    dict
        "power": fraction of nonnull variables discovered,
        "fdp": false discovery proportion,
        "rel_norm": relative Frobenius distance of the used covariance to the truth
    """
    n = 800
    p = 1500

    X = np.random.multivariate_normal(mean=np.zeros(p), cov=Sigma, size=(n,))
    X = X - X.mean(axis=0)
    X = X / np.linalg.norm(X, axis=0)

    print("made X")

    beta = knockpy.dgp.create_sparse_coefficients(p=p, sparsity=50/p, coeff_size=20)
    y = np.random.binomial(1, expit(X @ beta)) 

    print("made y")

    # graphical lasso
    if emp_cov == -1:
        Xs = X / X.std(axis=0)                              # unit variance: well-conditioned for GL
        print("starting graphical Lasso")
        gl = GraphicalLassoCV(cv=2, n_jobs=1, max_iter=1000, n_refinements=1).fit(Xs)
        C  = np.linalg.inv(gl.precision_)
        print("finished graphical lasso")

        print("alpha:", gl.alpha_)
        

        d  = np.sqrt(np.diag(C))
        Sigma_est = (C / np.outer(d, d)) / n                # correlation structure, then 1/n scale

        # model = GraphicalLassoCV(cv=2, max_iter = 500).fit(X)
        # Theta_hat = model.precision_

        # # 2. covariance implied by the glasso fit  (= model.covariance_ up to numerics)
        # C = np.linalg.inv(Theta_hat)

        # # 3. rescale the diagonal to the truth, preserve the correlation structure
        # r = np.sqrt((1/n) / np.diag(C))
        # Sigma_est = (r[:, None] * C) * r[None, :]   # = diag(r) C diag(r)

    elif emp_cov == 0:
        Sigma_est = Sigma

    elif emp_cov == 1:
        Sigma_hat = np.cov(X, rowvar=False, bias = True)
        rel_norm = np.linalg.norm(Sigma_hat - Sigma)/ np.linalg.norm(Sigma)

        return {"power": 0,
            "fdp": 0,
            "rel_norm": rel_norm
            }

    else:
        Sigma_hat = np.cov(X, rowvar=False, bias = True)

        Sigma_est = emp_cov * Sigma_hat + (1-emp_cov) * Sigma

    start = time.time()
    print(f"start knockoff {start}")
    #start the knockoff procedure
    kfilter = KnockoffFilter(
        ksampler="gaussian",
        fstat="lasso"
    )

    # make selection for LCD
    rejections = kfilter.forward(
        X=X,
        y=y,
        Sigma=Sigma_est,
        fdr=0.1, 
        fstat_kwargs = {"zstat": "coef",
            "antisym": "cd",
            "y_dist" : "binomial"},
        knockoff_kwargs={"method": "sdp"}
    )

    # rerun with the standardized knockoffs
    Xk = kfilter.Xk
    Xk = Xk - Xk.mean(axis=0)
    Xk = Xk/np.linalg.norm(Xk, axis=0)

    rejections = kfilter.forward(
        X=X,
        y=y,
        Xk = Xk,
        Sigma=Sigma_est,
        fdr=0.1, 
        fstat_kwargs = {"zstat": "coef", 
            "antisym": "cd",
            "y_dist" : "binomial"},
        knockoff_kwargs={"method": "sdp"}
    )

    W = kfilter.W
    tau = knockpy.knockoff_stats.data_dependent_threshhold(W, fdr=0.1, offset=0)
    rejections = (W >= tau).astype(float)
    power = np.dot(rejections, beta != 0) / (beta != 0).sum()
    fdp = np.dot(rejections, beta == 0) / max(1,rejections.sum())

    rel_norm = np.linalg.norm(Sigma_est - Sigma)/ np.linalg.norm(Sigma)

    return {"power": power,
            "fdp": fdp,
            "rel_norm": rel_norm,
            }

def safe_iter(emp_cov, Sigma):
    """
    Wrapper around replication_iter that retries up to 10 times when any exception
    occurs (e.g. random numerical failures), in the hope that a rerun with new random
    data succeeds.

    Parameters
    ----------
    emp_cov: float or int
        covariance specification passed to replication_iter
    Sigma: np.ndarray
        the true covariance matrix used to sample X

    Returns
    -------
    dict
        the result dictionary of the first successful replication_iter call

    Raises
    ------
    Exception
        if all 10 attempts fail
    """
    for _ in range(10):
        try:
            return replication_iter(emp_cov, Sigma)

        except Exception as e:
            print(f"trying again {e}")

    raise Exception(f"emp cov: {emp_cov} failed")


    
