# Integrability of a single mode density for two randomly switched affine flows

Yitzchak Shmalo

[Paper](main.pdf) · [LaTeX source](main.tex) · [Numerical checks](code/checks.py)

A point follows one of two affine flows with the same stable linear part. The modes alternate at constant rates. The paper asks when the stationary density for a specified mode belongs to Lᵖ.

Write D for minus the trace, χ for the largest contraction rate, and h for the largest size of a Jordan block at that rate minus one. For 1 < p < ∞, put θ = 1 − 1/p. The exit rate of the specified mode must exceed Dθ. The other rate must exceed (D − χ)θ, with equality allowed precisely when h(p − 1) > 1.

The paper gives the full boundedness criterion and estimates the volume above a high density level. For a real planar spectrum −α, −β with α ≥ β > 0, boundedness outside every neighbourhood of the specified centre holds exactly when the other exit rate is at least β. This includes the critical cases in [Bakhtin, Hurth, Lawley and Mattingly, Remark 1](https://arxiv.org/pdf/2009.01299v1).

## Reproduction

Build the paper with `tectonic main.tex`. Run the deterministic checks with Python 3.10 or later, NumPy and SciPy.

```
python -I -B code/checks.py
```

The checks compare compositions of the flows with the switch-time parametrization and its derivatives for seven matrices in dimensions two to six. They also check a section flux integral, 192 planar Jacobians, the cubic deficit in two spectral coordinates and a superlevel constant against the one-dimensional beta density. The proof is analytic and uses none of the numerical outputs.

The paper describes the use of generative AI and the earlier results on which it builds.
