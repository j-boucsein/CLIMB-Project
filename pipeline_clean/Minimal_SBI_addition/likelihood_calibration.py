"""Gaussian likelihood of the per-spectrum network estimates, calibrated on held-out boxes

The network gives one point estimate theta_hat per spectrum. For the spectra of one box (one theta) these
estimates scatter, and a Gaussian is fitted to them. Between the calibration boxes the mean of that Gaussian is
modelled as a polynomial in theta (degree 1 or 2) and its width as linear in theta (through log s):

    mu(theta),   Sigma(theta) = diag(s(theta)) R diag(s(theta))

with R one correlation matrix, the average over the calibration boxes.

The fitted mu(theta) misses the box means by far more than their statistical error (fit error, the differences
between the networks of the folds, and cosmic variance of a single box). This error does not average down with
more spectra, so every box gets a shared offset delta on top of the per-spectrum scatter eps_i:

    theta_hat_i = mu(theta) + delta + eps_i,   delta ~ N(0, C),   eps_i ~ N(0, Sigma(theta))

C is the covariance of the leave-one-out residuals of the mean fit. Integrating out delta, the mean m of the N
estimates of a set of spectra has the likelihood

    p(m | theta) = N(m; mu(theta), Sigma(theta) / N + C)

and with a flat prior the posterior is this likelihood, normalised. The scatter of the estimates around their
mean also depends on theta, but it is not used: the fit of s(theta) is too rough, and with thousands of
spectra any error in it outweighs everything else.

Only Omega_m, Omega_b and h enter. Omega_L = 1 - Omega_m in every box, so its estimate carries the same
information as the Omega_m estimate and would count it twice.
"""
import numpy as np

# columns of the network output (Omega_m, Omega_b, Omega_L, h) that enter the likelihood
LIKELIHOOD_COLUMNS = [0, 1, 3]
LIKELIHOOD_NAMES = ["Omega_m", "Omega_b", "h"]


def fit_box_gaussian(theta_hat):
    """Gaussian fit to the estimates from the spectra of one box

    Mean and standard deviation of the estimates, which is the maximum likelihood fit of a Gaussian to their
    histogram, and their correlation matrix

    Args:
        theta_hat (np.array): estimates, (n_spectra, 3)

    Returns:
        np.array: mean, (3,)
        np.array: standard deviation, (3,)
        np.array: correlation matrix, (3, 3)
    """
    theta_hat = np.asarray(theta_hat, dtype=np.float64)
    return theta_hat.mean(axis=0), theta_hat.std(axis=0, ddof=1), np.corrcoef(theta_hat, rowvar=False)


def _design(theta, degree):
    """Columns of a polynomial in theta: 1, theta_j and, for degree 2, all products theta_j theta_k (j <= k)"""
    theta = np.atleast_2d(theta)
    columns = [np.ones(len(theta))] + [theta[:, j] for j in range(theta.shape[1])]
    if degree == 2:
        columns += [theta[:, j] * theta[:, k] for j in range(theta.shape[1]) for k in range(j, theta.shape[1])]
    elif degree != 1:
        raise ValueError(f"degree must be 1 or 2, got {degree}")
    return np.column_stack(columns)


def _poly_fit(theta, values, degree):
    """Least squares coefficients of a polynomial in theta, one column per output"""
    return np.linalg.lstsq(_design(theta, degree), values, rcond=None)[0]


def fit_calibration(theta_true, means, stds, corrs, degree=1):
    """Fit mu(theta) (polynomial) and log s(theta) (linear) through the Gaussians of the calibration boxes

    The model error C is the covariance of the leave-one-out residuals of the mean: mu is fitted without one
    box and compared with that box's mean, for every box in turn. The residuals of the full fit would be too
    small, because every box pulls the fit towards itself

    Args:
        theta_true (np.array): true parameters of the boxes, (n_boxes, 3)
        means (np.array): means of the estimates, (n_boxes, 3)
        stds (np.array): standard deviations of the estimates, (n_boxes, 3)
        corrs (np.array): correlation matrices of the estimates, (n_boxes, 3, 3)
        degree (int, optional): degree of the polynomial mu(theta), 1 or 2

    Returns:
        dict: "mu_coef" (n_coefficients, 3) and "log_s_coef" (4, 3), the polynomial coefficients in the column
              order of _design, one column per estimated parameter. "degree" of mu. "corr": pooled correlation
              matrix, (3, 3). "model_cov": the model error C, (3, 3). "loo_residuals": (n_boxes, 3)
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    n_boxes = len(theta_true)
    n_coefficients = _design(theta_true[:1], degree).shape[1]
    # leave-one-out needs a determined fit without one box
    assert n_boxes > n_coefficients + 1, \
        f"{n_boxes} calibration boxes are too few for a leave-one-out fit with {n_coefficients} coefficients"

    mu_coef = _poly_fit(theta_true, means, degree)
    log_s_coef = _poly_fit(theta_true, np.log(stds), 1)

    # an average of correlation matrices is again a correlation matrix (unit diagonal, positive semi-definite)
    corr = np.mean(corrs, axis=0)

    loo_residuals = []
    for k in range(n_boxes):
        others = np.arange(n_boxes) != k
        coef = _poly_fit(theta_true[others], means[others], degree)
        loo_residuals.append(means[k] - _design(theta_true[k], degree)[0] @ coef)
    loo_residuals = np.array(loo_residuals)

    # second moment, not the covariance: a mean offset of the residuals is part of the model error too
    model_cov = loo_residuals.T @ loo_residuals / n_boxes

    return {"mu_coef": mu_coef, "log_s_coef": log_s_coef, "degree": degree, "corr": corr, "model_cov": model_cov,
            "loo_residuals": loo_residuals}


def mu_and_s(theta, calibration):
    """Mean and width of the per-spectrum estimates at the given theta

    Args:
        theta (np.array): parameters, (n_points, 3)
        calibration (dict): output of fit_calibration

    Returns:
        np.array: mu(theta), (n_points, 3)
        np.array: s(theta), (n_points, 3)
    """
    mu = _design(theta, int(calibration["degree"])) @ calibration["mu_coef"]
    s = np.exp(_design(theta, 1) @ calibration["log_s_coef"])
    return mu, s


def mean_covariance(theta, n_spectra, calibration):
    """Covariance of the mean of n_spectra estimates, Sigma(theta) / N + C

    Args:
        theta (np.array): parameters, (n_points, 3)
        n_spectra (int): number of spectra the mean is taken over
        calibration (dict): output of fit_calibration

    Returns:
        np.array: (n_points, 3, 3)
    """
    s = mu_and_s(theta, calibration)[1]
    sigma = s[:, :, None] * calibration["corr"][None] * s[:, None, :]
    return sigma / n_spectra + calibration["model_cov"][None]


def log_likelihood(mean_estimate, n_spectra, theta, calibration):
    """Log likelihood of the mean of the network estimates, log N(m; mu(theta), Sigma(theta) / N + C)

    Args:
        mean_estimate (np.array): mean m of the estimates of a set of spectra, (3,)
        n_spectra (int): number N of spectra in the set
        theta (np.array): parameters at which the likelihood is evaluated, (n_points, 3)
        calibration (dict): output of fit_calibration

    Returns:
        np.array: log likelihood at every point, (n_points,)
    """
    mu = mu_and_s(theta, calibration)[0]
    cov = mean_covariance(theta, n_spectra, calibration)

    r = np.asarray(mean_estimate, dtype=np.float64) - mu
    chi2 = np.einsum("pi,pij,pj->p", r, np.linalg.inv(cov), r)
    logdet = np.linalg.slogdet(cov)[1]

    return -0.5 * (chi2 + logdet + len(r[0]) * np.log(2 * np.pi))


def posterior_on_grid(mean_estimate, n_spectra, calibration, prior_lo, prior_hi, n_grid=60, drop=30.0, max_iter=10):
    """Posterior for a flat prior inside [prior_lo, prior_hi], evaluated on a grid

    The grid starts on the whole prior range and is then moved to the region where the log posterior lies
    within `drop` of its maximum (plus two grid cells on every side), until it stops changing. The model error
    C keeps the posterior at least a few grid cells wide, so the first grid does not miss it

    Args:
        mean_estimate (np.array): mean of the estimates of a set of spectra, (3,)
        n_spectra (int): number of spectra in the set
        calibration (dict): output of fit_calibration
        prior_lo, prior_hi (np.array): bounds of the flat prior, (3,) each
        n_grid (int, optional): grid points per parameter
        drop (float, optional): log posterior below its maximum that still counts as inside the posterior
        max_iter (int, optional): maximum number of grid placements

    Returns:
        list: the grid axes, one np.array of n_grid values per parameter
        np.array: posterior, normalised to sum 1, (n_grid, n_grid, n_grid)
    """
    prior_lo, prior_hi = np.asarray(prior_lo, dtype=np.float64), np.asarray(prior_hi, dtype=np.float64)
    lo, hi = prior_lo.copy(), prior_hi.copy()

    for _ in range(max_iter):
        axes = [np.linspace(lo[j], hi[j], n_grid) for j in range(len(lo))]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(lo))

        # flat prior: inside the prior range the log posterior is the log likelihood up to a constant
        log_post = log_likelihood(mean_estimate, n_spectra, grid, calibration)

        step = (hi - lo) / (n_grid - 1)
        region = grid[log_post > log_post.max() - drop]
        new_lo = np.maximum(region.min(axis=0) - 2 * step, prior_lo)
        new_hi = np.minimum(region.max(axis=0) + 2 * step, prior_hi)

        if np.all(np.abs(new_lo - lo) < 0.1 * (hi - lo)) and np.all(np.abs(new_hi - hi) < 0.1 * (hi - lo)):
            break
        lo, hi = new_lo, new_hi
    else:
        print(f"    Warning: the posterior grid did not settle in {max_iter} placements")

    posterior = np.exp(log_post - log_post.max())
    posterior /= posterior.sum()

    return axes, posterior.reshape((n_grid,) * len(lo))


def sample_posterior(axes, posterior, n_samples=200000, seed=0):
    """Draw samples from a grid posterior, each spread uniformly over its grid cell

    Args:
        axes (list): grid axes, output of posterior_on_grid
        posterior (np.array): posterior on the grid, output of posterior_on_grid
        n_samples (int, optional): number of samples
        seed (int, optional): seed of the random draws

    Returns:
        np.array: samples, (n_samples, 3)
    """
    rng = np.random.default_rng(seed)
    cells = np.unravel_index(rng.choice(posterior.size, size=n_samples, p=posterior.ravel()), posterior.shape)
    samples = [ax[cell] + (rng.random(n_samples) - 0.5) * (ax[1] - ax[0]) for ax, cell in zip(axes, cells)]
    return np.column_stack(samples)


def leave_one_out_z(theta_true, means, stds, corrs, n_spectra, prior_lo, prior_hi, degree=1):
    """Coverage check: the posterior of every calibration box from a calibration fitted without it

    The calibration without box k also estimates its model error C without box k (leave-one-out within the
    remaining boxes), so box k takes no part in its own test. For a calibrated posterior the z values scatter
    with a standard deviation of about 1

    Args:
        theta_true (np.array): true parameters of the boxes, (n_boxes, 3)
        means (np.array): means of the estimates, (n_boxes, 3)
        stds (np.array): standard deviations of the estimates, (n_boxes, 3)
        corrs (np.array): correlation matrices of the estimates, (n_boxes, 3, 3)
        n_spectra (np.array): number of spectra of every box, (n_boxes,)
        prior_lo, prior_hi (np.array): bounds of the flat prior, (3,) each
        degree (int, optional): degree of the polynomial mu(theta), 1 or 2

    Returns:
        np.array: z = (true - posterior mean) / posterior std, (n_boxes, 3)
        np.array: posterior std, (n_boxes, 3)
    """
    z, post_std = [], []

    for k in range(len(theta_true)):
        others = np.arange(len(theta_true)) != k
        calibration = fit_calibration(theta_true[others], means[others], stds[others], corrs[others], degree)

        axes, posterior = posterior_on_grid(means[k], n_spectra[k], calibration, prior_lo, prior_hi)
        samples = sample_posterior(axes, posterior, n_samples=50000)

        z.append((theta_true[k] - samples.mean(axis=0)) / samples.std(axis=0))
        post_std.append(samples.std(axis=0))

    return np.array(z), np.array(post_std)
