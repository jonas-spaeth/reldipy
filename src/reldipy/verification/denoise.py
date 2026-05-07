from abc import ABC, abstractmethod
from html import escape

import xarray as xr

from .slopes import (
    expected_denoise_gain_brier_score,
    expected_denoise_gain_mse,
    expected_relative_denoise_gain_brier_score,
    expected_relative_denoise_gain_mse,
    sampling_variance_of_mean,
    sampling_variance_of_probabilities,
)


class BaseDenoiser(ABC):
    """Abstract interface for denoisers that are fit on one dataset and applied to another."""

    def __init__(self) -> None:
        self._is_fitted = False
        self._fit_data: xr.DataArray | None = None
        self._case_dim: str | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _mark_fitted(self, data: xr.DataArray, case_dim: str) -> None:
        self._fit_data = data
        self._case_dim = case_dim
        self._is_fitted = True

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Denoiser must be fit before transform is called.")

    def _display_items(self) -> list[tuple[str, object]]:
        return []

    def _repr_items(self) -> list[tuple[str, object]]:
        return [("fitted", self.is_fitted), *self._display_items()]

    def _format_repr_value(self, value: object) -> str:
        if isinstance(value, xr.DataArray):
            if value.ndim == 0:
                return f"DataArray(scalar={value.item():.6g})"
            return f"DataArray(dims={tuple(value.dims)}, shape={value.shape})"
        return repr(value)

    def __repr__(self) -> str:
        items = ", ".join(
            f"{name}={self._format_repr_value(value)}"
            for name, value in self._repr_items()
        )
        return f"{type(self).__name__}({items})"

    def _repr_html_(self) -> str:
        rows = "".join(
            "<tr>"
            f"<th style='text-align:left;padding:4px 8px;'>{escape(name)}</th>"
            f"<td style='padding:4px 8px;'>{escape(self._format_repr_value(value))}</td>"
            "</tr>"
            for name, value in self._repr_items()
        )
        return (
            "<div style='display:inline-block;border:1px solid #d0d7de;"
            "border-radius:8px;overflow:hidden;font-family:monospace;'>"
            f"<div style='padding:6px 10px;background:#f6f8fa;font-weight:600;'>{escape(type(self).__name__)}</div>"
            "<table style='border-collapse:collapse;'>"
            f"{rows}"
            "</table></div>"
        )

    @abstractmethod
    def fit(self, data: xr.DataArray, **kwargs) -> "BaseDenoiser":
        """Estimate denoising parameters from a calibration dataset."""

    @abstractmethod
    def transform(self, data: xr.DataArray) -> xr.DataArray:
        """Apply fitted denoising parameters to a new dataset."""

    def fit_transform(self, data: xr.DataArray, **kwargs) -> xr.DataArray:
        self.fit(data, **kwargs)
        return self.transform(data)


class EnsembleMeanDenoiser(BaseDenoiser):
    """Denoise ensemble means using shrinkage set by finite-ensemble sampling noise."""

    def __init__(self, ens_dim: str = "number") -> None:
        super().__init__()
        self.ens_dim = ens_dim
        self.ens_size_current: int | None = None
        self.clim_mean: xr.DataArray | None = None
        self.beta: xr.DataArray | None = None
        self.noisevar: xr.DataArray | None = None
        self.samplevar: xr.DataArray | None = None

    def _display_items(self) -> list[tuple[str, object]]:
        items: list[tuple[str, object]] = [("ens_dim", self.ens_dim)]
        if self.is_fitted:
            items.extend(
                [
                    ("case_dim", self._case_dim),
                    ("ens_size_current", self.ens_size_current),
                    ("clim_mean", self.clim_mean),
                    ("beta", self.beta),
                    ("noisevar", self.noisevar),
                    ("samplevar", self.samplevar),
                ]
            )
        return items

    def fit(
        self,
        forecasts: xr.DataArray,
        case_dim: str = "start_date",
    ) -> "EnsembleMeanDenoiser":
        self.ens_size_current = forecasts.sizes[self.ens_dim]
        ensmean = forecasts.mean(self.ens_dim)
        self.clim_mean = ensmean.mean(case_dim)

        noisevar = sampling_variance_of_mean(forecasts, ens_dim=self.ens_dim)
        self.noisevar = noisevar.mean(case_dim)
        self.samplevar = ensmean.var(case_dim, ddof=1)
        self.beta = 1.0 - self.noisevar / self.samplevar

        self._mark_fitted(forecasts, case_dim)
        return self

    def transform(self, forecasts: xr.DataArray) -> xr.DataArray:
        self._require_fitted()
        assert self.clim_mean is not None
        assert self.beta is not None

        ensmean = forecasts.mean(self.ens_dim)
        return self.clim_mean + self.beta * (ensmean - self.clim_mean)

    def expected_mse_gain(
        self, ens_size_target: int | list[int] | None = None
    ) -> xr.DataArray:
        self._require_fitted()
        assert self._fit_data is not None
        assert self._case_dim is not None
        return expected_denoise_gain_mse(
            self._fit_data,
            ens_dim=self.ens_dim,
            case_dim=self._case_dim,
            ens_size_target=ens_size_target,
        )

    def expected_relative_mse_gain(
        self, ens_size_target: int | list[int] | None = None
    ) -> xr.DataArray:
        self._require_fitted()
        assert self._fit_data is not None
        assert self._case_dim is not None
        return expected_relative_denoise_gain_mse(
            self._fit_data,
            ens_dim=self.ens_dim,
            case_dim=self._case_dim,
            ens_size_target=ens_size_target,
        )

    def eff_ens_size(self) -> xr.DataArray:
        self._require_fitted()
        assert self.ens_size_current is not None
        assert self.beta is not None
        return self.ens_size_current / self.beta


class EnsembleProbabilityDenoiser(BaseDenoiser):
    """Denoise ensemble probabilities using shrinkage set by finite-ensemble sampling noise."""

    def __init__(
        self,
        ens_size: int,
        clip_beta: bool = True,
        clip_probs: bool = True,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.ens_size = ens_size
        self.clip_beta = clip_beta
        self.clip_probs = clip_probs
        self.eps = eps
        self.clim_prob: xr.DataArray | None = None
        self.beta: xr.DataArray | None = None
        self.noisevar: xr.DataArray | None = None
        self.samplevar: xr.DataArray | None = None

    def _display_items(self) -> list[tuple[str, object]]:
        items: list[tuple[str, object]] = [
            ("ens_size", self.ens_size),
            ("clip_beta", self.clip_beta),
            ("clip_probs", self.clip_probs),
            ("eps", self.eps),
        ]
        if self.is_fitted:
            items.extend(
                [
                    ("case_dim", self._case_dim),
                    ("clim_prob", self.clim_prob),
                    ("beta", self.beta),
                    ("noisevar", self.noisevar),
                    ("samplevar", self.samplevar),
                ]
            )
        return items

    def fit(
        self,
        probabilities: xr.DataArray,
        case_dim: str = "start_date",
    ) -> "EnsembleProbabilityDenoiser":
        self.clim_prob = probabilities.mean(case_dim)
        self.noisevar = sampling_variance_of_probabilities(
            probabilities, self.ens_size
        ).mean(case_dim)
        self.samplevar = probabilities.var(case_dim, ddof=1)
        self.beta = 1.0 - self.noisevar / xr.where(
            self.samplevar > self.eps, self.samplevar, self.eps
        )

        if self.clip_beta:
            self.beta = self.beta.clip(min=0.0, max=1.0)

        self._mark_fitted(probabilities, case_dim)
        return self

    def transform(self, probabilities: xr.DataArray) -> xr.DataArray:
        self._require_fitted()
        assert self.clim_prob is not None
        assert self.beta is not None

        denoised = self.clim_prob + self.beta * (probabilities - self.clim_prob)
        if self.clip_probs:
            denoised = denoised.clip(min=0.0, max=1.0)
        return denoised

    def expected_brier_score_gain(
        self, ens_size_target: int | list[int] | None = None
    ) -> xr.DataArray:
        self._require_fitted()
        assert self._fit_data is not None
        assert self._case_dim is not None
        return expected_denoise_gain_brier_score(
            self._fit_data,
            ens_size_current=self.ens_size,
            case_dim=self._case_dim,
            ens_size_target=ens_size_target,
        )

    def expected_relative_brier_score_gain(
        self, ens_size_target: int | list[int] | None = None
    ) -> xr.DataArray:
        self._require_fitted()
        assert self._fit_data is not None
        assert self._case_dim is not None
        return expected_relative_denoise_gain_brier_score(
            self._fit_data,
            ens_size_current=self.ens_size,
            case_dim=self._case_dim,
            ens_size_target=ens_size_target,
        )

    def eff_ens_size(self) -> xr.DataArray:
        self._require_fitted()
        assert self.ens_size is not None
        assert self.beta is not None
        return self.ens_size / self.beta
