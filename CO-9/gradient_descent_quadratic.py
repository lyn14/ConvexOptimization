"""
Problem 3: gradient descent for

    minimize f(x) = 1/2 * x^T A x,   A = diag(1, 100),   x in R^2,

with x0 = (1, 1)^T and stopping rule ||grad f(x_k)||_2 < 1e-8.

Two step-size rules are compared:

1. Constant step size.  For this quadratic, the eigenvalues of A are
   mu = 1 and L = 100, so the step size with the best worst-case
   contraction factor is

       alpha = 2 / (L + mu) = 2 / 101,

   and the contraction factor of the iteration is

       max |1 - alpha * lambda_i| = (L - mu) / (L + mu) = 99 / 101.

2. Exact line search, i.e.

       alpha_k = argmin_{t >= 0} f(x_k - t * grad f(x_k))
               = (g_k^T g_k) / (g_k^T A g_k),   g_k = grad f(x_k).

The script prints the initial point, k*, the final point and the final
gradient for each method, and saves

    gd_trajectories.png  -- one trajectory plot per method
    gd_logf.png          -- log f(x_k) versus k for both methods

Run with

    python gradient_descent_quadratic.py

Add "--show" to also open the interactive matplotlib windows.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt


A = np.diag([1.0, 100.0])
X0 = np.array([1.0, 1.0])
TOL = 1e-8
MAX_ITER = 100_000


def f(x):
    """Objective f(x) = 0.5 * x^T A x."""
    return 0.5 * float(x @ A @ x)


def grad_f(x):
    """Gradient of f: A x."""
    return A @ x


def constant_step(alpha):
    """Gradient descent with a fixed step size alpha."""
    x = X0.copy()
    xs = [x.copy()]
    gs = [grad_f(x)]
    for _ in range(MAX_ITER):
        if np.linalg.norm(gs[-1]) < TOL:
            break
        x = x - alpha * gs[-1]
        xs.append(x.copy())
        gs.append(grad_f(x))
    else:
        raise RuntimeError("constant-step gradient descent did not converge")

    return np.array(xs), np.array(gs)


def exact_line_search():
    """Steepest descent with the exact step size for a quadratic."""
    x = X0.copy()
    xs = [x.copy()]
    gs = [grad_f(x)]
    for _ in range(MAX_ITER):
        g = gs[-1]
        if np.linalg.norm(g) < TOL:
            break
        # phi(t) = f(x - t g) is a convex quadratic in t; its minimizer is
        # t* = (g^T g) / (g^T A g).  The denominator is positive for g != 0.
        alpha = float(g @ g) / float(g @ A @ g)
        x = x - alpha * g
        xs.append(x.copy())
        gs.append(grad_f(x))
    else:
        raise RuntimeError("exact-line-search gradient descent did not converge")

    return np.array(xs), np.array(gs)


def summarize(name, xs, gs):
    """Print the quantities requested in the problem statement."""
    k_star = len(xs) - 1
    x_final = xs[-1]
    g_final = gs[-1]
    print(f"\n{name}")
    print(f"  initial point x0        = ({X0[0]: .12e}, {X0[1]: .12e})")
    print(f"  iterations k*           = {k_star}")
    print(f"  final point x_k*        = ({x_final[0]: .12e}, {x_final[1]: .12e})")
    print(f"  final gradient grad f   = ({g_final[0]: .12e}, {g_final[1]: .12e})")
    print(f"  ||grad f(x_k*)||_2      = {np.linalg.norm(g_final): .12e}")
    print(f"  f(x_k*)                 = {f(x_final): .12e}")
    return k_star, x_final, g_final


def plot_trajectories(results):
    """Plot each trajectory in the x1-x2 plane over evenly spaced contours."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), constrained_layout=True)

    lim = 1.15
    grid = np.linspace(-lim, lim, 600)
    X, Y = np.meshgrid(grid, grid)
    Z = 0.5 * (X**2 + 100.0 * Y**2)

    # Contour lines of f with a fixed interval of 5, from 0.5 to f(x0) = 50.5.
    contour_step = 5.0
    levels = np.arange(0.5, f(X0) + 0.5 * contour_step, contour_step)

    trajectory_colors = ["#c0392b", "#1f6fb2"]
    for ax, (name, xs, _gs), color in zip(axes, results, trajectory_colors):
        cs = ax.contour(
            X, Y, Z,
            levels=levels,
            colors="#8fa3b0",
            linewidths=0.8,
            alpha=0.9,
        )
        ax.clabel(
            cs,
            levels=levels,
            inline=True,
            fontsize=7,
            fmt=lambda v: f"{v:g}",
            colors="#445566",
        )

        every = max(1, (len(xs) - 1) // 18)
        ax.plot(
            xs[:, 0],
            xs[:, 1],
            color=color,
            linewidth=1.0,
            marker="o",
            markersize=2.8,
            markevery=every,
            label=r"$x_k$ trajectory",
            zorder=3,
        )
        ax.plot(xs[0, 0], xs[0, 1], "o", color="#2ca02c", markersize=8,
                label=r"start $x_0$", zorder=4)
        ax.plot(xs[-1, 0], xs[-1, 1], "s", color="black", markersize=7,
                label=r"final $x_{k^*}$", zorder=4)
        ax.annotate(r"$x_0$", xs[0], xytext=(8, 8), textcoords="offset points")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.set_title(f"{name}\n" + r"$k^*=%d$" % (len(xs) - 1))
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    fig.suptitle(
        r"Gradient descent on $f(x)=\frac{1}{2}x^T\,\mathrm{diag}(1,100)\,x$"
        "\n" + r"evenly spaced contours: $\Delta f=5$",
        fontsize=13,
    )
    fig.savefig("gd_trajectories.png", dpi=180, bbox_inches="tight")
    return fig


def plot_log_f(results):
    """Plot log f(x_k) against k: full comparison plus exact-line-search zoom."""
    fig, (ax, ax_zoom) = plt.subplots(
        1, 2, figsize=(13.0, 5.0), constrained_layout=True
    )

    colors = ["#1f77b4", "#d62728"]
    logs = []
    for (name, xs, _gs), color in zip(results, colors):
        fs = np.array([f(x) for x in xs])
        log_f = np.log(np.maximum(fs, np.finfo(float).tiny))
        logs.append(log_f)
        ax.plot(np.arange(len(xs)), log_f, color=color, linewidth=1.6,
                label=f"{name}  ($k^*={len(xs) - 1}$)")

    ax.set_xlabel(r"iteration $k$")
    ax.set_ylabel(r"$\log f(x_k)$  (natural logarithm)")
    ax.set_title("full run")
    ax.legend()
    ax.grid(alpha=0.3)

    # Exact line search stops after k* = 9 updates, so on the full scale its
    # curve is nearly vertical.  Show it separately with a useful k-range.
    k_exact = np.arange(len(logs[1]))
    ax_zoom.plot(k_exact, logs[1], color="#d62728", linewidth=1.4,
                 marker="o", markersize=4)
    ax_zoom.set_xlim(-0.4, 10.4)
    ax_zoom.set_xlabel(r"iteration $k$")
    ax_zoom.set_ylabel(r"$\log f(x_k)$  (natural logarithm)")
    ax_zoom.set_title(r"exact line search: all $k^*+1=10$ iterates")
    ax_zoom.grid(alpha=0.3)
    ax_zoom.annotate(
        r"$k^*=9$",
        xy=(k_exact[-1], logs[1][-1]),
        xytext=(7.0, -20.0),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
        fontsize=9,
    )

    fig.suptitle(r"Convergence of $\log f(x_k)$", fontsize=13)
    fig.savefig("gd_logf.png", dpi=180, bbox_inches="tight")
    return fig


def main():
    alpha_constant = 2.0 / 101.0
    print("=" * 78)
    print("Gradient descent for f(x) = 1/2 x^T diag(1, 100) x")
    print(f"x0 = {X0},  tolerance = {TOL:g}")
    print(f"constant step alpha = 2/101 = {alpha_constant:.12f}")
    print(f"contraction factor  = 99/101 = {99.0 / 101.0:.12f}")
    print("=" * 78)

    results = []
    for name, (xs, gs) in [
        (r"Constant step size $\alpha=2/101$", constant_step(alpha_constant)),
        ("Exact line search", exact_line_search()),
    ]:
        summarize(name, xs, gs)
        results.append((name, xs, gs))

    plot_trajectories(results)
    plot_log_f(results)

    print("\nSaved figures:")
    print("  gd_trajectories.png")
    print("  gd_logf.png")

    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
