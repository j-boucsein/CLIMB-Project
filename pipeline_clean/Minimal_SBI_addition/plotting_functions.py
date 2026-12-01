import os
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator
import corner
import numpy as np


def make_corner_plot(y_pred, save_path, true_params=None, save_plot=True, show_plot=True):
    # true_params: (Omega_m, Omega_b, Omega_L, h) of the simulated box, drawn as black lines; None (e.g. SDSS) draws no lines
    # Your inferred samples
    samples = y_pred  # shape (N, 4)

    # The samples are one point estimate per spectrum, so the axes carry a hat. The plot shows how these
    # estimates scatter between spectra, which is not the uncertainty of the parameters
    labels = [
        r"$\hat{\Omega}_{\mathrm{m}}$",
        r"$\hat{\Omega}_{\mathrm{b}}$",
        r"$\hat{\Omega}_{\Lambda}$",
        r"$\hat{h}$"
    ]

    # Global matplotlib style tweaks (very Planck-y)
    style = {
        "font.size": 12,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2
    }
    # the settings from before are put back at the end, so the style only applies to this plot
    style_before = {key: plt.rcParams[key] for key in style}
    plt.rcParams.update(style)

    fig = corner.corner(
        samples,
        labels=labels,
        bins=50,
        smooth=1.2,
        color="#1f77b4",
        plot_datapoints=False,
        fill_contours=True,
        levels=(0.68, 0.95),
        contour_kwargs={"linewidths": [1, 1]},
        hist_kwargs={"density": True, "linewidth": 1.6},
    )

    fig.suptitle(f"Per-spectrum point estimates ({len(samples)} spectra)")

    axes = np.array(fig.axes).reshape((4, 4))

    # Overlay the true parameters of the box
    for i in range(4 if true_params is not None else 0):
        # Diagonal: 1D constraints
        ax = axes[i, i]
        ax.axvline(true_params[i], color="black", lw=2)

        # Off-diagonal: true-value crosshairs
        for j in range(i):
            ax = axes[i, j]
            ax.axvline(true_params[j], color="black", lw=1)
            ax.axhline(true_params[i], color="black", lw=1)

    # Define tighter limits (tune as needed). They cover the whole range of the training labels
    # (Omega_m 0.16-0.47, Omega_b 0.02-0.10, Omega_L 0.53-0.84)
    omega_m_lim = (0.1, 0.5)
    omega_b_lim = (0.0, 0.11)
    omega_L_lim = (0.5, 0.9)

    # Diagonal panels
    axes[0, 0].set_xlim(omega_m_lim)
    axes[1, 1].set_xlim(omega_b_lim)
    axes[2, 2].set_xlim(omega_L_lim)

    # Off-diagonal panels involving Ωm
    for i in range(1, 4):
        axes[i, 0].set_xlim(omega_m_lim)
        axes[0, i].set_ylim(omega_m_lim)

    # Off-diagonal panels involving ΩΛ
    for i in range(4):
        if i != 2:
            axes[2, i].set_ylim(omega_L_lim)
            axes[i, 2].set_xlim(omega_L_lim)

    # Off-diagonal panels involving Ωb
    for i in range(4):
        if i != 1:
            axes[1, i].set_ylim(omega_b_lim)
            axes[i, 1].set_xlim(omega_b_lim)

    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path, format="PDF")
    if show_plot:
        plt.show()
    plt.close()

    plt.rcParams.update(style_before)


def plot_test_inference_errorbars(y_true, y_pred, save_path, save_plot=False):
    params = [r"$\Omega_m$", r"$\Omega_b$", r"$\Omega_\Lambda$", r"$h$"]

    y_true_by_param = [y_true[:, i] for i in range(len(params))]
    y_pred_by_param = [y_pred[:, i] for i in range(len(params))]

    fig, axs = plt.subplots(2, 2, figsize=(8, 8))

    for index in range(4):

        y_true_par = y_true_by_param[index]
        y_pred_par = y_pred_by_param[index]

        y_pred_mean_par = []
        y_pred_std_par = []
        y_true_unique_par = []
        y_pred_per_unique_value = []
        for true_value in set(y_true_par):
            y_pred_this_true_value = y_pred_par[y_true_par == true_value]
            mean_this_true_value = y_pred_this_true_value.mean()
            std_this_true_value = y_pred_this_true_value.std()

            y_pred_std_par.append(std_this_true_value)
            y_pred_mean_par.append(mean_this_true_value)
            y_true_unique_par.append(true_value)

            y_pred_per_unique_value.append(y_pred_this_true_value)

        ax = axs[index%2, index//2]

        ax.set_box_aspect(1)

        ax.plot(sorted(y_true_par), sorted(y_true_par), linestyle="--", c="red", alpha=0.7, zorder=2)

        ax.scatter(y_true_par, y_pred_par, alpha=0.5, c="lightgrey", zorder=1, label="inference points", rasterized=True)
        ax.errorbar(y_true_unique_par, y_pred_mean_par, yerr=y_pred_std_par, linestyle="None", marker="x", color="black", zorder=3, label=r"mean with 1 $\sigma$ std")

        ax.set_xlabel(r"y true $\theta_{\star}$")
        ax.set_ylabel(r"y pred $\hat{\theta}$")
        ax.set_title(f"{params[index]}")
        # ax.legend(prop={'size': 8})

    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path, format="PDF")
    plt.show()
    plt.close(fig)


def plot_test_inference_colors(y_true, y_pred, save_path, save_plot=False):
    params = [r"$\Omega_m$", r"$\Omega_b$", r"$\Omega_\Lambda$", r"$h$"]

    y_true_by_param = [y_true[:, i] for i in range(len(params))]
    y_pred_by_param = [y_pred[:, i] for i in range(len(params))]

    fig, axs = plt.subplots(2, 2, figsize=(8, 7.15), constrained_layout=True)

    images = []
    smallest_values = []

    for index in range(4):

        y_true_par = y_true_by_param[index]
        y_pred_par = y_pred_by_param[index]

        # ---------- mean and std per true value ----------
        y_pred_mean_par = []
        y_pred_std_par = []
        y_true_unique_par = []

        for true_value in np.unique(y_true_par):
            y_pred_this_true_value = y_pred_par[y_true_par == true_value]
            y_pred_mean_par.append(y_pred_this_true_value.mean())
            y_pred_std_par.append(y_pred_this_true_value.std())
            y_true_unique_par.append(true_value)

        # ---------- equally spaced bins ----------
        n_bins =  35 # len(np.unique(y_true_par))

        x_min, x_max = y_true_par.min(), y_true_par.max()
        y_min, y_max = y_pred_par.min(), y_pred_par.max()

        x_edges = np.linspace(x_min, x_max, n_bins + 1)
        y_edges = np.linspace(y_min, y_max, n_bins + 1)

        # ---------- 2D histogram ----------
        H, _, _ = np.histogram2d(
            y_true_par,
            y_pred_par,
            bins=[x_edges, y_edges]
        )

        # sum over y for each x-bin
        col_sums = H.sum(axis=1, keepdims=True)

        # avoid division by zero for empty columns
        H_norm = np.divide(
            H,
            col_sums,
            out=np.zeros_like(H),
            where=col_sums > 0
        )

        H_norm[H_norm == 0] = np.nan

        ax = axs[index % 2, index // 2]

        ax.set_box_aspect(1)

        # ---------- density image ----------
        # the colour scale is set after the loop, when the smallest value of all four panels is known
        im = ax.imshow(
            H_norm.T,
            origin="lower",
            extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
            cmap="magma",
            aspect="auto",
            zorder=1
        )
        images.append(im)
        smallest_values.append(np.nanmin(H_norm))

        # ---------- y = x line ----------
        line_min = min(x_min, y_min)
        line_max = max(x_max, y_max)

        ax.plot(
            [line_min, line_max],
            [line_min, line_max],
            linestyle="--",
            c="black",
            alpha=0.5,
            zorder=3
        )

        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_title(params[index])

        ax.set_xlabel(r"y true $\theta_{\star}$")
        ax.set_ylabel(r"y pred $\hat{\theta}$")

    # ---------- one colour scale for all panels, so that the colorbar is valid for each of them ----------
    common_norm = LogNorm(vmin=min(smallest_values), vmax=1.0)
    for im in images:
        im.set_norm(common_norm)

    # ---------- colorbar ----------
    cbar = fig.colorbar(im, ax=axs, fraction=0.046, pad=0.04)
    cbar.set_label(r"$p(\hat{\theta}_1, ..., \hat{\theta}_n \mid \theta_{\star})$")

    if save_plot:
        plt.savefig(save_path, format="PDF")
    plt.show()
    plt.close(fig)


def plot_all_PDFs(y_true, y_pred, save_path, save_plot=True):

    params = ["Omega_m", "Omega_b", "Omega_L", "H0"]
    params_plot_name = [r"$\Omega_m$", r"$\Omega_b$", r"$\Omega_\Lambda$", r"$h$"]

    for index in range(4):

        y_true_par = y_true[:, index]
        y_pred_par = y_pred[:, index]

        # ---------- unique true values ----------
        y_true_unique = np.sort(np.unique(y_true_par))

        x_edges = []
        x_edges.append(y_true_unique[0]-(y_true_unique[1]-y_true_unique[0])/2)  # manually add first edge
        for i in range(len(y_true_unique)-1):
            x_edges.append(y_true_unique[i]+(y_true_unique[i+1]-y_true_unique[i])/2)
        x_edges.append(y_true_unique[-1]+(y_true_unique[-1]-y_true_unique[-2])/2)  # manually add last edge
        x_edges = np.array(x_edges)

        # make y bins equally spaced
        n_bins = len(y_true_unique)
        y_min, y_max = y_pred_par.min(), y_pred_par.max()
        y_edges = np.linspace(y_min, y_max, n_bins + 1)

        # ---------- 2D histogram ----------
        H, _, _ = np.histogram2d(
            y_true_par,
            y_pred_par,
            bins=[x_edges, y_edges]
        )

        # ---------- column-wise normalization ----------
        col_sums = H.sum(axis=1, keepdims=True)
        H_norm = np.divide(
            H,
            col_sums,
            out=np.zeros_like(H),
            where=col_sums > 0
        )

        # ---------- remove zeros ----------
        H_norm[H_norm == 0] = np.nan

        # ---------- y-bin centers ----------
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])


        n_x = len(y_true_unique)

        # count non-empty columns
        non_empty_indices = [i for i in range(n_x) if not np.all(np.isnan(H_norm[i, :]))]

        n_non_empty = len(non_empty_indices)
        n_cols = 5  # or any number you like
        n_rows = int(np.ceil(n_non_empty / n_cols))

        fig, axs = plt.subplots(
            n_rows, n_cols,
            figsize=(8, 4),
            sharex=True,
            sharey=True
        )

        fig.suptitle(rf"Likelihood slices for {params_plot_name[index]}", y=0.995)

        # normalize x-values to [0,1] for colormap
        norm_x = (y_true_unique[non_empty_indices] - y_true_par.min()) / (y_true_par.max() - y_true_par.min())
        colors = plt.cm.winter(norm_x)

        # flatten axs to make indexing easier
        axs = axs.T.flatten()

        for plot_idx, i in enumerate(non_empty_indices):
            x_val = y_true_unique[i]
            hist_1d = H_norm[i, :]
            
            ax = axs[plot_idx]
            ax.plot(y_centers, hist_1d, lw=2.0, color=colors[plot_idx])
            ax.axvline(x=x_val, color="black", linestyle="-")


        for j in range(len(non_empty_indices), len(axs)):
            axs[j].axis("off")

        plt.subplots_adjust(
            left=0.05,
            right=0.98,
            top=0.94,
            bottom=0.05,
            wspace=0.0,
            hspace=0.0
        )    


        for i, ax in enumerate(axs[:n_non_empty]):
            # set log y-axis
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-4)

            # manually enable minor ticks for the y-axis
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(1.0, 10.0, 3)*0.1, numticks=4))

            # ticks inside, no labels
            ax.tick_params(
                axis='both',
                which='both',       # major AND minor
                labelbottom=False,
                labelleft=False,
                direction='in',
                length=3
            )

        # one label per axis for the whole figure, so it does not depend on the number of panels. The x axis
        # of every panel is the predicted value, the black line marks the true value
        fig.supxlabel(r"$\hat{\theta}$")
        fig.supylabel(r"$p(\hat{\theta}_1, ..., \hat{\theta}_n \mid \theta_{\star})$")

        if save_plot:
            # splitext only cuts off the file ending, also when a folder or the model name contains a dot
            save_path_base, save_path_ending = os.path.splitext(save_path)
            save_path_mod = f"{save_path_base}_{params[index]}{save_path_ending}"
            plt.savefig(save_path_mod, format="PDF")
        plt.show()
        plt.close(fig)


def plot_curvature_param(y_true, y_pred, save_path, save_plot=True):
    params = ["Omega_m", "Omega_b", "Omega_L", "h"]

    y_true_by_param = [y_true[:, i] for i in range(len(params))]
    y_pred_by_param = [y_pred[:, i] for i in range(len(params))]

    fig, axs = plt.subplots(1, 1, figsize=(8, 3))

    y_true_Om = y_true_by_param[0]
    y_true_OL = y_true_by_param[2]

    y_pred_Om = y_pred_by_param[0]
    y_pred_OL = y_pred_by_param[2]

    y_true_par = y_true_Om

    # ---------- mean and std per true value ----------
    y_true_unique_par = []
    y_sum_Om_OL = []
    y_sum_Om_OL_mean = []
    y_sum_Om_OL_std = []

    for true_value in np.unique(y_true_par):
        y_pred_this_true_Om = y_pred_Om[y_true_par == true_value]
        y_pred_this_true_OL = y_pred_OL[y_true_par == true_value]
        Om_OL_sum = 1 - (y_pred_this_true_Om + y_pred_this_true_OL)
        y_sum_Om_OL.append(Om_OL_sum)
        y_sum_Om_OL_mean.append(Om_OL_sum.mean())
        y_sum_Om_OL_std.append(Om_OL_sum.std())
        y_true_unique_par.append(true_value)

    axs.plot(y_true_unique_par, [0 for _ in range(len(y_true_unique_par))], linestyle="--", c="red")
    axs.errorbar(y_true_unique_par, y_sum_Om_OL_mean, y_sum_Om_OL_std, y_sum_Om_OL_std, linestyle="None", marker="o", c="black", label=r"1-($\Omega_m$+$\Omega_\Lambda$) mean")
   
    axs.set_ylim([-4e-3, 4e-3])
    axs.set_xlabel(r"true $\Omega_m$")
    axs.set_ylabel(r"k")
    axs.set_title("Infered curvature parameter")
    axs.legend()

    plt.tight_layout()

    if save_plot:
        plt.savefig(save_path, format="PDF")
    plt.show()
    plt.close(fig)


def make_posterior_corner_plot(samples, save_path, prior_lo, prior_hi, true_params=None, title="Posterior"):
    """Corner plot of samples from the posterior of (Omega_m, Omega_b, h)

    Unlike make_corner_plot, the samples are draws from p(theta | all spectra), so the axes carry no hat. The
    axes always span the whole prior range, so the width of the posterior can be compared with it

    Args:
        samples (np.array): posterior samples, (n_samples, 3)
        save_path (string): path of the PDF
        prior_lo (np.array): lower bounds of the prior, (3,), the lower axis limits
        prior_hi (np.array): upper bounds of the prior, (3,), the upper axis limits
        true_params (np.array, optional): (Omega_m, Omega_b, h) of the simulated box, drawn as black lines
        title (string, optional): title of the figure
    """
    labels = [r"$\Omega_{\mathrm{m}}$", r"$\Omega_{\mathrm{b}}$", r"$h$"]

    ranges = list(zip(prior_lo, prior_hi))

    # same style as make_corner_plot, only for this figure
    style = {
        "font.size": 12,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2
    }
    with plt.rc_context(style):
        fig = corner.corner(
            samples,
            labels=labels,
            range=ranges,
            bins=50,
            smooth=1.0,
            color="#1f77b4",
            plot_datapoints=False,
            fill_contours=True,
            levels=(0.68, 0.95),
            truths=true_params,
            truth_color="black",
            show_titles=True,
            title_fmt=".4f",
            hist_kwargs={"density": True, "linewidth": 1.6},
        )
        fig.suptitle(title, y=1.04)
        fig.savefig(save_path, format="PDF", bbox_inches="tight")
    plt.close(fig)