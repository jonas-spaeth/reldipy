# reldipy

Diagnostics to evaluate ensemble size-aware conditional reliability of ensemble forecasts.

```{warning}
**reldipy is under active development.** The API is not yet stable: names, signatures,
and return values may change without notice between releases. Pin an exact version if
you depend on it for reproducible results.
```

`reldipy` provides tools to quantify how reliable an ensemble forecast is *conditional* on
the forecast itself, while accounting for the finite size of the ensemble. Because ensemble
statistics (means, variances, probabilities) are estimated from a limited number of members,
they carry sampling noise that biases classical reliability diagnostics. `reldipy` makes that
noise explicit through *ideal slopes*, the *reliability ratio*, and denoising estimators.

```{seealso}
The basis of the theory implemented here is derived and evaluated in:

Spaeth, J., and C. D. Roberts (2026): [*Ensemble Size Effects on Conditional Reliability
Estimates: Slope Attenuation Bias and Correction
Methods*](https://arxiv.org/abs/2604.05946). arXiv:2604.05946.
```

## Installation

```bash
pip install -e .
```

## Quick start

```python
import reldipy

# Theoretical regression slope of observation means on ensemble means
# for a perfectly reliable forecast of finite ensemble size.
slope = reldipy.verification.ideal_slope_ensmean_obsmean(
    forecasts, ens_dim="number", case_dim="start_date"
)
```

## Package layout

| Subpackage | Purpose |
| --- | --- |
| {mod}`reldipy.verification` | Ideal slopes, reliability ratios, scores, and denoising estimators |
| {mod}`reldipy.utils` | Binning, quantile transforms, bootstrap confidence intervals |
| {mod}`reldipy.toymodel` | Synthetic forecast generation and evaluation for testing theory |
| {mod}`reldipy.plotting` | Helpers for reliability and spread–error plots |

```{toctree}
:maxdepth: 2
:hidden:

demo
api
```
