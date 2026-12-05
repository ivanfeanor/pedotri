"""Integration tests for the full 0.3 SoC workflow.

These tests stitch together every 0.3 primitive
(``aggregate_depths`` → ``zonal_aggregate`` → ``combine`` plus the
``classify`` + ``classify_all`` surface) on synthetic inputs that
mirror what a production agronomic pipeline plugs in. They double as
executable specifications of how the pieces are meant to chain.

No network is required. The fixtures fabricate SoilGrids- and
WorldCover-shaped data inline.
"""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pedotri
from pedotri.uncertainty import Quantiles
from pedotri.zonal import aggregate_depths, zonal_aggregate

if TYPE_CHECKING:
    from collections.abc import Callable

    from pedotri.zonal import AggregateDistribution, ZonalAggregate


_STOCK_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "aoi_soc_stock.py"
aggregate_stock: Callable[..., tuple[ZonalAggregate, AggregateDistribution]] = runpy.run_path(
    str(_STOCK_EXAMPLE)
)["aggregate_stock"]

H, W = 80, 80
WORLDCOVER_CROPLAND = 40
WORLDCOVER_TREE = 10


def test_carbon_stock_in_tonnes_per_hectare() -> None:
    def layer(values: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean = np.array([values])
        return mean, mean, mean

    _, stock = aggregate_stock(
        {"top": layer([20])},
        {"top": layer([1.3])},
        {"top": 0.30},
        region=np.array([[True]]),
        pixel_area_m2=10_000,
        n_samples=3,
        seed=2,
    )
    np.testing.assert_allclose(stock.samples, 78)

    # Soil volume is 1,000 m³ per pixel and layer. Sum each layer's
    # local carbon mass (10 + 60 + 40 + 10 tonnes).
    _, stock = aggregate_stock(
        {"a": layer([10, 30]), "b": layer([20, 10])},
        {"a": layer([1, 2]), "b": layer([2, 1])},
        {"a": 0.1, "b": 0.1},
        region=np.array([[True, True]]),
        pixel_area_m2=10_000,
        n_samples=3,
        seed=2,
    )
    np.testing.assert_allclose(stock.samples, 120)


def test_stock_integer_concentration_preserves_uncertainty() -> None:
    density = np.array([[1.3]])
    bd_layers = {"top": (density, density - 0.1, density + 0.1)}
    samples = []
    for dtype in [np.float64, np.int16]:
        concentration = np.array([[200]], dtype=dtype)
        agg, stock = aggregate_stock(
            {"top": (concentration, concentration, concentration)},
            bd_layers,
            {"top": 0.30},
            region=np.array([[True]]),
            pixel_area_m2=10_000,
            n_samples=4,
            seed=2,
        )
        assert agg.n_pixels_used == 1
        samples.append(stock.samples)
    np.testing.assert_array_equal(samples[0], samples[1])


@pytest.mark.parametrize("role", ["soc", "bd", "uncertainty"])
def test_stock_rejects_broadcastable_layer_shape(role: str) -> None:
    layer = np.ones((2, 2))
    short = np.ones((2, 1))
    with pytest.raises(ValueError, match="shape"):
        aggregate_stock(
            {
                "top": (
                    short if role == "soc" else layer,
                    short if role == "uncertainty" else layer,
                    short if role == "uncertainty" else layer,
                )
            },
            {"top": (short if role == "bd" else layer, layer, layer)},
            {"top": 0.3},
            region=np.ones(layer.shape, dtype=bool),
            pixel_area_m2=10_000,
            n_samples=1,
            seed=1,
        )


def _synthetic_layer(
    mean: float, halfwidth: float, *, shape: tuple[int, int] = (H, W), seed: int = 0
) -> dict[str, Any]:
    """Return a per-depth spec ready to pass to aggregate_depths()."""
    rng = np.random.default_rng(seed)
    m = np.full(shape, mean, dtype=np.float64) + rng.normal(scale=0.25, size=shape)
    return {"mean": m, "uncertainty": Quantiles(m - halfwidth, m + halfwidth)}


def _half_cropland_mask() -> np.ndarray:
    mask = np.full((H, W), WORLDCOVER_TREE, dtype=np.int32)
    mask[:, ::2] = WORLDCOVER_CROPLAND
    return mask


# --- Full SOC stock chain -----------------------------------------------


def test_depth_and_zonal_aggregation_independent_runs_match() -> None:
    """Same depth bands and seed give repeatable regional concentrations."""
    region = np.zeros((H, W), dtype=bool)
    region[H // 2 :, W // 2 :] = True
    mask = _half_cropland_mask()

    weights = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}
    soc_depths = {
        "0-5cm": _synthetic_layer(24.0, 4.0, seed=11),
        "5-15cm": _synthetic_layer(22.0, 4.0, seed=12),
        "15-30cm": _synthetic_layer(19.0, 4.0, seed=13),
    }
    bd_depths = {
        "0-5cm": _synthetic_layer(1.30, 0.10, seed=21),
        "5-15cm": _synthetic_layer(1.35, 0.10, seed=22),
        "15-30cm": _synthetic_layer(1.40, 0.10, seed=23),
    }

    def run() -> tuple[float, float, float]:
        soc_mean, soc_q = aggregate_depths(soc_depths, weights)
        bd_mean, bd_q = aggregate_depths(bd_depths, weights)
        agg = zonal_aggregate(
            region=region,
            properties={
                "soc": {"mean": soc_mean, "uncertainty": soc_q},
                "bd": {"mean": bd_mean, "uncertainty": bd_q},
            },
            mask=mask,
            mask_include=[WORLDCOVER_CROPLAND],
            n_samples=400,
            seed=777,
        )
        # Both marginals should be replayable after depth and zonal aggregation.
        return agg["soc"].mean, agg["bd"].q05, agg["bd"].q95

    a = run()
    b = run()
    assert a == b


def test_full_soc_stock_workflow_qbounds_bracket_mean() -> None:
    region = np.ones((H, W), dtype=bool)
    mean_soc = np.full((H, W), 20.0)
    mean_bd = np.full((H, W), 1.3)
    _, stock = aggregate_stock(
        {"top": (mean_soc, mean_soc - 2, mean_soc + 2)},
        {"top": (mean_bd, mean_bd - 0.1, mean_bd + 0.1)},
        {"top": 0.30},
        region=region,
        pixel_area_m2=10_000.0,
        n_samples=600,
        seed=99,
    )
    assert stock.q05 < stock.mean < stock.q95
    assert stock.mean == pytest.approx(78 * H * W, rel=0.005)


# --- classify_all from the same SoilGrids-like data -----------------------


def test_classify_all_from_soilgrids_quantiles_chain() -> None:
    """Mock-SoilGrids → classify_all → ClassifyResult under every 2-axis scheme."""
    # Fake SoilGrids response for one pixel at (27, 45) percent.
    sand, clay = 27.0, 45.0
    out = pedotri.classify_all(sand=sand, clay=clay)
    assert "USDA" in out
    assert "FAO" in out
    # Every result should sit inside some class polygon (these values are
    # not at a corner / edge).
    assert all(r.key is not None for r in out.values())


# --- raster classify with uncertainty + downstream queries ----------------


def test_raster_classify_then_class_probability_query() -> None:
    """Classify a synthetic raster with uncertainty, then ask for the
    pixel-wise probability of a specific class."""
    from pedotri.raster import classify_array_with_uncertainty

    sand = np.full((20, 20), 27.0)
    clay = np.full((20, 20), 45.0)
    r = classify_array_with_uncertainty(
        sand,
        clay,
        sand_uncertainty=Quantiles(sand - 4, sand + 4),
        clay_uncertainty=Quantiles(clay - 4, clay + 4),
        classification="USDA",
        method="monte_carlo",
        n_samples=400,
        seed=3,
    )
    p_clay = r.class_probability("clay")
    assert p_clay.shape == sand.shape
    # Most pixels are firmly in "clay" — mean probability should be high.
    assert float(p_clay.mean()) > 0.5
