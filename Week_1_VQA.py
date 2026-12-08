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
    # Week 1 demo: a one-qubit variational circuit

    Circuit: $|0\rangle \to R_Y(\theta) \to$ measure. &nbsp; Loss: $C(\theta)=\langle Z\rangle=P(0)-P(1)$.
    """)
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np, plt


@app.cell(hide_code=True)
def _(np):
    # ---- the shared example circuit (week 2 uses these same definitions) ----
    # |0> --[ RY(theta) ]--[ measure in Z ]
    I2 = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ket0 = np.array([1, 0], dtype=complex)

    def ry(t):
        """Rotation gate RY(t) = exp(-i t Y / 2) = cos(t/2) I - i sin(t/2) Y."""
        return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * Y

    def state(theta):
        """|psi(theta)> = RY(theta)|0>."""
        return ry(theta) @ ket0

    def probs(theta):
        """Born rule: [P(0), P(1)] = |amplitudes|^2."""
        return np.abs(state(theta)) ** 2

    def cost(theta):
        """Loss C(theta) = <psi| Z |psi> = P(0) - P(1). Exact value: cos(theta)."""
        psi = state(theta)
        return float(np.real(psi.conj() @ Z @ psi))

    def grad(theta):
        """dC/dtheta from two runs of the same circuit (parameter-shift rule, see week 2)."""
        return 0.5 * (cost(theta + np.pi / 2) - cost(theta - np.pi / 2))

    return cost, grad, probs


@app.cell(hide_code=True)
def _(mo):
    theta_slider = mo.ui.slider(
        -3.14, 3.14, step=0.01, value=0.6,
        label="circuit parameter θ", full_width=True, show_value=True,
    )
    mo.vstack([mo.md("## 1. Change θ, watch the measurement probabilities"), theta_slider])
    return (theta_slider,)


@app.cell(hide_code=True)
def _(cost, mo, np, plt, probs, theta_slider):
    _theta = float(theta_slider.value)
    _p0, _p1 = probs(_theta)
    _xs = np.linspace(-np.pi, np.pi, 400)
    _P = np.array([probs(_v) for _v in _xs])

    _fig, (_axc, _axb) = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})

    # Left: both probabilities as functions of theta, with the current theta marked.
    _axc.plot(_xs, _P[:, 0], color="#4c6ef5", lw=2, label="P(0)")
    _axc.plot(_xs, _P[:, 1], color="#e8590c", lw=2, label="P(1)")
    _axc.axvline(_theta, color="0.4", ls="--", lw=1)
    _axc.scatter([_theta, _theta], [_p0, _p1], color=["#4c6ef5", "#e8590c"], s=50, zorder=5,
                 edgecolor="white", linewidth=1.5)
    _axc.set_xticks(
        [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
        [r"$-\pi$", r"$-\frac{\pi}{2}$", "0", r"$\frac{\pi}{2}$", r"$\pi$"],
    )
    _axc.set_xlim(-np.pi, np.pi)
    _axc.set_ylim(-0.03, 1.05)
    _axc.set_xlabel(r"$\theta$")
    _axc.set_ylabel("probability")
    _axc.grid(alpha=0.25)
    _axc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    # Right: the two outcome probabilities at the current theta.
    _axb.bar([0, 1], [_p0, _p1], width=0.55, color=["#4c6ef5", "#e8590c"])
    _axb.set_xticks([0, 1], [f"outcome 0\nP = {_p0:.3f}", f"outcome 1\nP = {_p1:.3f}"])
    _axb.set_ylim(0, 1.05)
    _axb.grid(axis="y", alpha=0.25)
    _axb.set_title(f"at θ = {_theta:.2f}", fontsize=10)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(
                rf"$P(0)={_p0:.3f}$, $\;P(1)={_p1:.3f}$, $\;$ loss $C(\theta)=P(0)-P(1)={cost(_theta):+.3f}$"
            ),
            _fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    lr = mo.ui.slider(0.05, 1.0, step=0.05, value=0.3, label="learning rate η", full_width=True, show_value=True)
    steps = mo.ui.slider(5, 60, step=5, value=25, label="steps", full_width=True, show_value=True)
    mo.vstack(
        [
            mo.md(
                "## 2. Train θ by gradient descent\n\n"
                "Goal: minimize the loss (make the qubit read 1). Training starts from θ above."
            ),
            mo.hstack([lr, steps], widths="equal", gap=2),
        ]
    )
    return lr, steps


@app.cell(hide_code=True)
def _(cost, grad, lr, mo, np, plt, steps, theta_slider):
    _eta = float(lr.value)
    _thetas = [float(theta_slider.value)]
    for _ in range(int(steps.value)):
        _thetas.append(_thetas[-1] - _eta * grad(_thetas[-1]))  # theta <- theta - eta dC/dtheta
    _losses = np.array([cost(_t) for _t in _thetas])

    _fig, _ax = plt.subplots(figsize=(8, 3.6))
    _ax.plot(np.arange(len(_losses)), _losses, color="#4c6ef5", lw=2, marker="o", ms=3.5,
             label="loss during training")
    _ax.axhline(-1, color="#2f9e44", ls="--", lw=1.5, label="best possible (−1)")
    _ax.set_xlabel("step")
    _ax.set_ylabel(r"loss $C=\langle Z\rangle$")
    _ax.set_ylim(-1.1, 1.1)
    _ax.grid(alpha=0.25)
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(
                f"Loss went from **{_losses[0]:+.4f}** to **{_losses[-1]:+.4f}** in {steps.value} steps "
                f"(final θ = {_thetas[-1]:+.3f})."
            ),
            _fig,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
