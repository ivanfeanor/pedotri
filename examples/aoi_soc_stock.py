"""End-to-end: SOC stock with uncertainty for an AOI restricted to cropland.

For each depth and pixel, multiply SOC concentration by bulk density and
layer thickness to obtain carbon mass per square metre. Sum the layers,
select cropland, then scale the regional mean by its valid area. This
synthetic example assumes equal-area pixels, fine earth throughout, and
independent SOC and density errors both within and between layers.
"""

from __future__ import annotations

import numpy as np

from pedotri.audit import AuditTrail, Provenance
from pedotri.uncertainty import sigma_from_quantiles
from pedotri.zonal import AggregateDistribution, ZonalAggregate, zonal_aggregate

H, W = 200, 200
PIXEL_SIDE_M = 100
Layer = tuple[np.ndarray, np.ndarray, np.ndarray]
RNG_SEED = 11
N_SAMPLES = 1000

# Cropland class in ESA WorldCover v200. Re-exported as
# ``pedotri.sources.worldcover.CROPLAND``.
WORLDCOVER_CROPLAND = 40


def build_synthetic_aoi():
    """A 200 × 200 grid; the bottom-right quadrant is the AOI."""
    region = np.zeros((H, W), dtype=bool)
    region[H // 2 :, W // 2 :] = True
    return region


def build_synthetic_worldcover():
    """Half cropland (code 40), half tree-cover (code 10), in a stripe pattern.

    Mimics what ``worldcover.fetch_aoi(bbox).array`` returns when an
    AOI straddles the boundary between two land-cover classes.
    """
    mask = np.full((H, W), 10, dtype=np.int32)  # tree cover
    mask[:, ::2] = WORLDCOVER_CROPLAND  # every other column = cropland
    return mask


def build_synthetic_soilgrids_depth(mean_value: float, q_halfwidth: float, noise_seed: int):
    """Return a single-depth (mean, Q05, Q95) raster trio for one property."""
    rng = np.random.default_rng(noise_seed)
    mean_arr = np.full((H, W), mean_value, dtype=np.float64) + rng.normal(scale=0.4, size=(H, W))
    q05_arr = mean_arr - q_halfwidth
    q95_arr = mean_arr + q_halfwidth
    return mean_arr, q05_arr, q95_arr


def aggregate_stock(
    soc_layers: dict[str, Layer],
    bd_layers: dict[str, Layer],
    thickness_m: dict[str, float],
    *,
    region: np.ndarray,
    pixel_area_m2: float,
    n_samples: int,
    seed: int,
    mask: np.ndarray | None = None,
    correlation_range: float | None = None,
) -> tuple[ZonalAggregate, AggregateDistribution]:
    """Estimate tonnes of SOC across valid equal-area pixels and soil layers.

    Means and 5th/95th percentiles are in g/kg (SOC) and t/m³ (bulk density).
    For independent inputs X and Y, Var(XY) includes Var(X) × Var(Y).
    We use the product moments to approximate column stock by a normal
    distribution before sampling spatially correlated fields.
    """
    if (
        not thickness_m
        or soc_layers.keys() != thickness_m.keys()
        or bd_layers.keys() != thickness_m.keys()
    ):
        raise ValueError("Provide SOC, bulk density and thickness for the same depths.")
    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("Pixel area must be finite and positive.")
    column_mean = np.zeros(region.shape)
    column_variance = np.zeros(region.shape)
    for depth, thickness in thickness_m.items():
        if not np.isfinite(thickness) or thickness <= 0:
            raise ValueError(f"{depth}: layer thickness must be finite and positive.")
        soc, soc_lo, soc_hi = soc_layers[depth]
        bd, bd_lo, bd_hi = bd_layers[depth]
        if any(band.shape != region.shape for band in (soc, soc_lo, soc_hi, bd, bd_lo, bd_hi)):
            raise ValueError(f"{depth}: each SOC and bulk density band must match {region.shape=}.")
        soc = np.asarray(soc, dtype=np.float64)
        bd = np.asarray(bd, dtype=np.float64)
        soc_var = sigma_from_quantiles(soc_lo, soc_hi) ** 2
        bd_var = sigma_from_quantiles(bd_lo, bd_hi) ** 2
        # g/kg divided by 1000 gives t C / t soil; density is already t/m³.
        scale = thickness / 1000
        column_mean += scale * soc * bd
        column_variance += scale**2 * (soc_var * bd**2 + bd_var * soc**2 + soc_var * bd_var)

    recipe = Provenance(
        operation="example.soc_column_stock",
        parameters={
            "layer_thickness_m": thickness_m,
            "pixel_area_m2": pixel_area_m2,
            "soc_units": "g/kg",
            "bd_units": "t/m³",
            "stock_units": "t/m²",
            "assumption": "independent SOC and bulk density errors across inputs and depths",
        },
    )
    agg = zonal_aggregate(
        region=region,
        properties={"stock_per_m2": (column_mean, np.sqrt(column_variance))},
        mask=mask,
        mask_include=[WORLDCOVER_CROPLAND] if mask is not None else None,
        n_samples=n_samples,
        seed=seed,
        correlation_range=correlation_range,
        upstream=[recipe],
    )
    area_m2 = agg.n_pixels_used * pixel_area_m2
    total = agg.combine(lambda stock_per_m2: stock_per_m2 * area_m2, name="soc_stock_tonnes")
    return agg, total


def main() -> None:
    region = build_synthetic_aoi()
    land_cover = build_synthetic_worldcover()

    # --- Multi-depth SoilGrids stack -----------------------------------
    # SOC and BD at three standard depths. In production these would
    # come from rasterio file reads or pedotri.sources.soilgrids.
    soc_depths = {
        "0-5cm": build_synthetic_soilgrids_depth(24.0, 4.0, noise_seed=1),
        "5-15cm": build_synthetic_soilgrids_depth(22.0, 4.0, noise_seed=2),
        "15-30cm": build_synthetic_soilgrids_depth(19.0, 4.0, noise_seed=3),
    }
    bd_depths = {
        "0-5cm": build_synthetic_soilgrids_depth(1.30, 0.10, noise_seed=4),
        "5-15cm": build_synthetic_soilgrids_depth(1.35, 0.10, noise_seed=5),
        "15-30cm": build_synthetic_soilgrids_depth(1.40, 0.10, noise_seed=6),
    }

    agg, stock = aggregate_stock(
        soc_depths,
        bd_depths,
        {"0-5cm": 0.05, "5-15cm": 0.10, "15-30cm": 0.15},
        region=region,
        mask=land_cover,
        pixel_area_m2=PIXEL_SIDE_M**2,
        correlation_range=4.0,
        n_samples=N_SAMPLES,
        seed=RNG_SEED,
    )
    aoi_area_m2 = agg.n_pixels_used * PIXEL_SIDE_M**2

    # --- Report --------------------------------------------------------
    print(f"AOI region pixels:   {agg.region_pixels:,}")
    print(f"Cropland pixels:     {agg.n_pixels_used:,}")
    print(f"Mask coverage:       {agg.mask_coverage:.1%}")
    print(f"Cropland area:       {aoi_area_m2:,.0f} m² = {aoi_area_m2 / 10_000:.1f} ha")
    print()
    print(
        f"SOC stock (t/AOI):   mean={stock.mean:8.1f}  "
        f"Q05={stock.q05:8.1f}  Q95={stock.q95:8.1f}  "
        f"σ={stock.std:7.2f}"
    )

    # --- 0.4: ISO 14067 audit trail ------------------------------------
    # Every result already carries its own ``provenance`` record; the
    # ``AuditTrail`` collector is just a flat log you'd typically save
    # alongside the result for a reviewer.
    trail = AuditTrail(metadata={"workflow": "examples/aoi_soc_stock.py"})
    trail.append(agg.provenance)
    if stock.provenance is not None:
        trail.append(stock.provenance)
    print()
    print(f"Audit records:       {len(trail.records)}")
    print(f"Pedotri version:     {agg.provenance.software['version']}")
    print(f"Recorded seed:       {agg.provenance.seed}")
    print(f"Correlation range:   {agg.provenance.parameters['correlation_range']}")


if __name__ == "__main__":
    main()
