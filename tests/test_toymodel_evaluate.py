import numpy as np
import pytest

from reldipy.toymodel import (
    MeanMeanEvaluation,
    ProbabilityFrequencyEvaluation,
    SpreadErrorEvaluation,
    SyntheticForecasts,
)


@pytest.fixture
def syntheticFcsts():
    nt = 100
    m = 20
    true_mean = np.linspace(0.0, 1.0, nt)
    model_mean = np.linspace(0.0, 1.0, nt) + np.random.uniform(-0.1, 0.1, nt)
    true_variance = np.linspace(1.0, 3.0, nt)
    model_variance = np.linspace(1.0, 3.0, nt) + np.random.uniform(-0.5, 0.5, nt)
    return SyntheticForecasts(
        n_timesteps=nt,
        m_ensemble_members=m,
        true_variance=true_variance,
        model_variance=model_variance,
        true_mean=true_mean,
        model_mean=model_mean,
        distribution="normal",
        probability_intervals=[(-float("inf"), -1.0), (-1.0, 1.0), (1.0, float("inf"))],
    )


def test_MeanMeanEvaluation(syntheticFcsts):
    ds = syntheticFcsts.to_dataset()

    evaluator = MeanMeanEvaluation(
        data=ds,
        variable_for_conditioning="ens_mean",
        variable_for_evaluation="obs",
        ens_dim="member",
        case_dim="time",
        bins=5,
    )

    empirical_slope = evaluator.get_empirical_slope()
    ideal_slope_from_ensemble_stats = evaluator.get_estimated_slope()
    ideal_slope_from_population_stats = evaluator.get_analytical_slope()

    print(
        empirical_slope,
        ideal_slope_from_ensemble_stats,
        ideal_slope_from_population_stats,
    )


def test_SpreadErrorEvaluation(syntheticFcsts):
    ds = syntheticFcsts.to_dataset()

    evaluator = SpreadErrorEvaluation(
        data=ds,
        variable_for_conditioning="ens_variance",
        variable_for_evaluation="unbiased_squared_error",
        ens_dim="member",
        case_dim="time",
        bins=5,
    )

    empirical_slope = evaluator.get_empirical_slope()
    ideal_slope_from_ensemble_stats = evaluator.get_estimated_slope()
    ideal_slope_from_population_stats = evaluator.get_analytical_slope()

    print(
        empirical_slope,
        ideal_slope_from_ensemble_stats,
        ideal_slope_from_population_stats,
    )


def test_ProbabilityFrequencyEvaluation(syntheticFcsts):
    ds = syntheticFcsts.to_dataset()

    print(ds)

    # Generate ensemble probabilities of exceeding 0.0
    ens_probs = (ds["forecast"] > 0.0).mean(dim="member")
    ds["ens_prob"] = ens_probs

    evaluator = ProbabilityFrequencyEvaluation(
        data=ds,
        variable_for_conditioning="ens_p_interval",
        variable_for_evaluation="obs_interval_indicator",
        ens_dim="member",
        case_dim="time",
        bins=5,
    )

    empirical_slope = evaluator.get_empirical_slope()
    ideal_slope_from_ensemble_stats = evaluator.get_estimated_slope()
    ideal_slope_from_population_stats = evaluator.get_analytical_slope()

    print(
        empirical_slope,
        ideal_slope_from_ensemble_stats,
        ideal_slope_from_population_stats,
    )
