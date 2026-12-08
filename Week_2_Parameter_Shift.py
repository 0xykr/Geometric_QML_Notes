# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Week 2: the parameter-shift rule vs finite differences

    Training a variational circuit needs the slope $dC/d\theta$ of the loss $C$ with respect to the
    circuit parameter $\theta$. We compare three ways to get it on the same one-qubit circuit:

    **Exact.** Differentiate the quantum state analytically. Only possible in a simulator.

    **Parameter-shift.** Two circuit runs:

    $$\frac{dC}{d\theta}=\frac12\Big[C\big(\theta+\tfrac{\pi}{2}\big)-C\big(\theta-\tfrac{\pi}{2}\big)\Big]$$

    **Finite difference.** Also two circuit runs, with a small step $h$:

    $$\frac{dC}{d\theta}\approx\frac{C(\theta+h)-C(\theta)}{h}\ \text{(forward)}\qquad
    \frac{dC}{d\theta}\approx\frac{C(\theta+h)-C(\theta-h)}{2h}\ \text{(central)}$$

    Move the sliders. The parameter-shift answer never depends on $h$. The finite-difference answer does.
    """)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    # one colour per method, used in every figure
    COL_EXACT = "#111111"
    COL_SHIFT = "#1c7ed6"
    COL_FD = "#e8590c"
    return COL_EXACT, COL_FD, COL_SHIFT, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The circuit (shared with week 1)

    One qubit starts in $|0\rangle$ and a rotation $R_Y(\theta)=e^{-i\theta Y/2}$ is applied.
    We measure $Z$, so the loss is $C(\theta)=\langle Z\rangle=P(0)-P(1)=\cos\theta$.
    """)
    return


@app.cell
def _(np):
    # =====================================================================
    # THE SHARED CIRCUIT. If week 1 uses a different circuit, change ONLY this cell.
    #   state(theta)   : the state the circuit prepares
    #   GENERATOR      : the Pauli matrix G in the gate exp(-i theta G / 2)
    #   OBSERVABLE     : what we measure (the loss is its expectation value)
    # Parameter-shift is valid when the parameter sits in one gate exp(-i theta G / 2) with G^2 = I.
    # =====================================================================
    _I = np.eye(2, dtype=complex)
    _X = np.array([[0, 1], [1, 0]], dtype=complex)
    _Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    _Z = np.array([[1, 0], [0, -1]], dtype=complex)

    GENERATOR = _Y
    OBSERVABLE = _Z
    KET0 = np.array([1, 0], dtype=complex)

    def state(theta):
        """|psi(theta)> = exp(-i theta G / 2) |0> = (cos(theta/2) I - i sin(theta/2) G) |0>."""
        gate = np.cos(theta / 2) * _I - 1j * np.sin(theta / 2) * GENERATOR
        return gate @ KET0

    def loss(theta):
        """C(theta) = <psi| O |psi>. On hardware this is one circuit run (averaged over shots)."""
        psi = state(theta)
        return float(np.real(psi.conj() @ OBSERVABLE @ psi))

    def exact_derivative(theta):
        """Analytic derivative. d|psi>/dtheta = (-i/2) G |psi>, so dC/dtheta = 2 Re <psi| O d|psi>."""
        psi = state(theta)
        dpsi = -0.5j * (GENERATOR @ psi)
        return float(2 * np.real(psi.conj() @ OBSERVABLE @ dpsi))

    def shift_derivative(theta):
        """Parameter-shift rule: two circuit runs, no step size."""
        return 0.5 * (loss(theta + np.pi / 2) - loss(theta - np.pi / 2))

    def fd_derivative(theta, h, scheme):
        """Finite difference with step h. Both schemes use two circuit runs."""
        if scheme == "forward":
            return (loss(theta + h) - loss(theta)) / h
        return (loss(theta + h) - loss(theta - h)) / (2 * h)

    return exact_derivative, fd_derivative, loss, shift_derivative


@app.cell(hide_code=True)
def _(mo, np):
    theta_slider = mo.ui.slider(
        -np.pi, np.pi, step=0.05, value=1.0, label="circuit parameter θ", full_width=True, show_value=True
    )
    logh_slider = mo.ui.slider(
        -9, 0.6, step=0.1, value=-0.5, label="step size h  (shown as log₁₀ h)", full_width=True, show_value=True
    )
    scheme_dropdown = mo.ui.dropdown(
        options=["forward", "central"], value="forward", label="finite-difference type"
    )
    mo.vstack(
        [
            mo.md("## 1. Choose θ and the finite-difference step h"),
            mo.hstack([theta_slider, logh_slider], widths="equal", gap=2),
            scheme_dropdown,
        ]
    )
    return logh_slider, scheme_dropdown, theta_slider


@app.cell(hide_code=True)
def _(
    exact_derivative,
    fd_derivative,
    logh_slider,
    loss,
    mo,
    scheme_dropdown,
    shift_derivative,
    theta_slider,
):
    theta0 = theta_slider.value
    step_h = 10 ** logh_slider.value
    scheme = scheme_dropdown.value

    d_exact = exact_derivative(theta0)
    d_shift = shift_derivative(theta0)
    d_fd = fd_derivative(theta0, step_h, scheme)

    def _err(v):
        return f"{abs(v - d_exact):.2e}"

    table = (
        "| method | dC/dθ | absolute error | circuit runs |\n"
        "|:--|--:|--:|--:|\n"
        f"| exact (analytic) | {d_exact:+.8f} | 0 | n/a (simulator only) |\n"
        f"| parameter-shift | {d_shift:+.8f} | {_err(d_shift)} | 2 |\n"
        f"| finite difference ({scheme}, h = {step_h:.2g}) | {d_fd:+.8f} | {_err(d_fd)} | 2 |\n"
    )
    mo.vstack(
        [
            mo.md(f"**Loss** $C(\\theta)={loss(theta0):+.6f}$ at $\\theta={theta0:+.2f}$"),
            mo.md(table),
        ]
    )
    return d_exact, d_fd, d_shift, scheme, step_h, theta0


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The slope each method reports

    Each line passes through the current point with the slope that method computed.
    The parameter-shift line lies exactly on the true tangent. The finite-difference line is tilted
    unless $h$ is small.
    """)
    return


@app.cell(hide_code=True)
def _(
    COL_EXACT,
    COL_FD,
    COL_SHIFT,
    d_exact,
    d_fd,
    d_shift,
    loss,
    np,
    plt,
    scheme,
    step_h,
    theta0,
):
    grid_a = np.linspace(-np.pi, np.pi, 400)
    curve_a = np.array([loss(v) for v in grid_a])
    c_here = loss(theta0)
    span = 1.3
    seg = np.linspace(theta0 - span, theta0 + span, 10)

    fig_a, ax_a = plt.subplots(figsize=(8, 4.4))
    ax_a.plot(grid_a, curve_a, color="#adb5bd", lw=2.5, label=r"loss $C(\theta)=\cos\theta$")
    ax_a.plot(seg, c_here + d_exact * (seg - theta0), color=COL_EXACT, lw=4, alpha=0.9, label="exact slope")
    ax_a.plot(seg, c_here + d_shift * (seg - theta0), color=COL_SHIFT, lw=2, ls="--", label="parameter-shift slope")
    ax_a.plot(seg, c_here + d_fd * (seg - theta0), color=COL_FD, lw=2.2, label=f"finite-difference slope ({scheme}, h={step_h:.2g})")
    ax_a.scatter([theta0], [c_here], color="black", zorder=6, s=45)

    # the circuit runs each method actually uses
    shift_pts = [theta0 + np.pi / 2, theta0 - np.pi / 2]
    ax_a.scatter(shift_pts, [loss(t) for t in shift_pts], color=COL_SHIFT, zorder=5, s=70,
                 label=r"parameter-shift runs at $\theta\pm\pi/2$")
    fd_pts = [theta0 + step_h] if scheme == "forward" else [theta0 + step_h, theta0 - step_h]
    ax_a.scatter(fd_pts, [loss(t) for t in fd_pts], color=COL_FD, marker="s", zorder=5, s=55,
                 label="finite-difference extra run(s)")

    ax_a.set_xlim(-np.pi, np.pi)
    ax_a.set_ylim(-1.5, 1.5)
    ax_a.set_xlabel(r"circuit parameter $\theta$")
    ax_a.set_ylabel(r"loss $C(\theta)$")
    ax_a.grid(alpha=0.25)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig_a.tight_layout()
    fig_a
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. How the error changes with the step size

    For this $\theta$, the error of each method as $h$ varies. Parameter-shift is a flat line because it
    has no $h$. Finite differences get better as $h$ shrinks (forward error $\propto h$, central error
    $\propto h^2$) until rounding error in the computer takes over at very small $h$.
    """)
    return


@app.cell(hide_code=True)
def _(
    COL_FD,
    COL_SHIFT,
    exact_derivative,
    fd_derivative,
    logh_slider,
    np,
    plt,
    shift_derivative,
    theta0,
):
    h_grid = np.logspace(-9, 0.6, 220)
    truth = exact_derivative(theta0)
    floor = 1e-16  # machine precision; also keeps exact zeros visible on a log axis
    err_fwd = np.array([abs(fd_derivative(theta0, hv, "forward") - truth) for hv in h_grid])
    err_cen = np.array([abs(fd_derivative(theta0, hv, "central") - truth) for hv in h_grid])
    err_shift = max(abs(shift_derivative(theta0) - truth), floor)

    fig_b, ax_b = plt.subplots(figsize=(8, 4.4))
    ax_b.loglog(h_grid, np.maximum(err_fwd, floor), color=COL_FD, lw=2.2, label="finite difference, forward")
    ax_b.loglog(h_grid, np.maximum(err_cen, floor), color=COL_FD, lw=2.2, ls=":", label="finite difference, central")
    ax_b.axhline(err_shift, color=COL_SHIFT, lw=2.6, label="parameter-shift (no step size; at machine precision)")
    ax_b.axvline(10 ** logh_slider.value, color="#868e96", lw=1.2, ls="--")
    ax_b.text(10 ** logh_slider.value, 3e-16, " your h", color="#495057", va="bottom", ha="left", fontsize=11)
    ax_b.set_xlabel(r"finite-difference step $h$")
    ax_b.set_ylabel(r"absolute error in $dC/d\theta$")
    ax_b.set_ylim(1e-17, 10)
    ax_b.grid(alpha=0.25, which="major")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig_b.tight_layout()
    fig_b
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Takeaways

    - Parameter-shift gives the **exact** derivative from two circuit runs at fixed points $\theta\pm\pi/2$. It is not an approximation, and it has no step size to tune.
    - A finite difference is an **approximation**: too large an $h$ gives truncation error, and a very small $h$ gives rounding error (and, on real hardware, amplifies measurement noise by $1/h$).
    - **When it applies:** the parameter must enter through one gate $e^{-i\theta G/2}$ with $G^2=I$ (for example $R_X$, $R_Y$, $R_Z$). Other gates need extensions.
    """)
    return


if __name__ == "__main__":
    app.run()
