# Pedotransfer functions

The `pedotri.ptf` subpackage estimates soil hydraulic properties from texture (and optional organic matter, bulk density, topsoil indicator).

## Saxton-Rawls (2006)

The most widely used PTF for agronomy. Takes sand, clay, and organic matter; returns wilting point, field capacity, saturation, available water, saturated hydraulic conductivity, bulk density, and air-entry tension.

```python
from pedotri.ptf import saxton_rawls

r = saxton_rawls(sand=40, clay=20, organic_matter=2.0)
r.wilting_point             # theta at 1500 kPa (m³/m³)
r.field_capacity            # theta at  33 kPa (m³/m³)
r.saturation                # theta at saturation (m³/m³)
r.available_water           # field_capacity - wilting_point
r.saturated_conductivity    # K_s (mm/h)
r.bulk_density              # g/cm³
r.air_entry_tension         # kPa

# Compaction adjustment per Saxton-Rawls 2006 Eq. 6-7:
r_compacted = saxton_rawls(40, 20, 2.0, density_factor=1.10)
r_compacted.bulk_density    # ~10 % denser than `r.bulk_density`
r_compacted.saturation      # reduced porosity under compaction
```

The regression uses sand and clay as mass fractions and organic matter as a percentage. With 65% sand, 10% clay, and 2.5% organic matter, it gives a field capacity of 0.179 m³/m³ and a saturation of 0.450 m³/m³, matching the rounded sandy-loam example in [Table 3 of Saxton and Rawls (2006)](https://doi.org/10.2136/sssaj2005.0117).

The authors fitted the equations to 1,722 mineral A-horizon samples with up to 8% organic matter, up to 60% clay, and bulk density between 1.0 and 1.8 g/cm³. They advise against applying the regression above 8% organic matter. Values outside the calibration range are extrapolations. If an input yields inconsistent water contents or a nonpositive bulk density, the function raises `InvalidInputError` before estimating conductivity. Air-entry tension is the direct regression estimate and can be negative for sandy samples, as shown in Figure 1D of the paper.

**Reference:** Saxton, K.E. & Rawls, W.J. (2006). *Soil water characteristic estimates by texture and organic matter for hydrologic solutions.* Soil Science Society of America Journal 70(5): 1569–1578.

## Wösten 1999 / HYPRES

A continuous PTF for Mualem-van Genuchten parameters, used as the basis for European HYPRES soil-hydraulic database.

```python
from pedotri.ptf import wosten

w = wosten(
    sand=40, silt=40, clay=20,
    organic_matter=2.0,
    bulk_density=1.4,
    topsoil=True,
)
w.theta_r                  # residual water content (fixed at 0.01 in HYPRES)
w.theta_s                  # saturated water content
w.alpha                    # van Genuchten alpha (1/cm)
w.n                        # van Genuchten n
w.saturated_conductivity   # K_s (cm/day)
w.l                        # Mualem pore-connectivity parameter
```

**Reference:** Wösten, J.H.M., Lilly, A., Nemes, A., Le Bas, C. (1999). *Development and use of a database of hydraulic properties of European soils.* Geoderma 90(3-4): 169–185.

## Vectorized inputs

Both functions accept either scalar or array-like inputs and adapt the return type accordingly:

```python
results = saxton_rawls(
    sand=[60, 20, 70],
    clay=[10, 50, 5],
    organic_matter=2.0,         # broadcast across the array
)
# returns list[SaxtonRawlsResult] of length 3
```

## Choosing between Saxton-Rawls and Wösten

- **Saxton-Rawls** is the easier API (sand + clay + OM only) and gives point estimates of the agronomic water-balance quantities directly.
- **Wösten 1999** returns the parameters of the *continuous* water-retention curve, which you can then evaluate at any matric potential. Use it when you need the full curve or are coupling pedotri to a hydrological model that expects van Genuchten parameters.

## Validation

Tests compare Saxton–Rawls water contents and conductivity against the published Table 3 values. When using either PTF for a field sample, account for the regression's calibration range and compare estimates against measured soil properties when available.
