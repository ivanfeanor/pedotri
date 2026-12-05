"""Smoke tests for built-in classification TOML files.

Each TOML must load cleanly into a validated :class:`Classification`
and meet basic invariants: non-empty classes, valid polygons,
declared locales for at least English.
"""

from __future__ import annotations

from importlib.resources import files
from typing import TYPE_CHECKING

import pytest

import pedotri
from pedotri.loader import load_classification

if TYPE_CHECKING:
    from pedotri.schema import Classification

_BUILTIN = [
    "usda",
    "fao",
    "international",
    "isss",
    "hypres",
    "geppa",
    "jamagne",
    "embrapa",
    "ka5",
    "kachinsky",
    "northcote",
    "ptg",
    "ptg_legacy",
    "china",
    "avery",
    "rus2004",
]


def _load(name: str) -> Classification:
    resource = files("pedotri._data.classifications").joinpath(f"{name}.toml")
    return load_classification(resource.read_bytes())


@pytest.mark.parametrize("name", _BUILTIN)
def test_builtin_loads(name: str) -> None:
    c = _load(name)
    assert c.key == name.upper()
    assert len(c.classes) >= 3
    assert "en" in c.locales()


@pytest.mark.parametrize("name", _BUILTIN)
def test_builtin_classes_have_english_names(name: str) -> None:
    c = _load(name)
    for cls in c.classes:
        assert "en" in cls.names, f"{c.key}.{cls.key} missing en name"


@pytest.mark.parametrize("name", _BUILTIN)
def test_builtin_classes_have_reference(name: str) -> None:
    c = _load(name)
    assert c.reference is not None
    assert len(c.reference) > 20


def test_usda_has_twelve_classes() -> None:
    c = _load("usda")
    assert len(c.classes) == 12
    keys = set(c.class_keys())
    assert keys == {
        "clay",
        "silty_clay",
        "silty_clay_loam",
        "sandy_clay",
        "sandy_clay_loam",
        "clay_loam",
        "silt",
        "silt_loam",
        "loam",
        "sand",
        "loamy_sand",
        "sandy_loam",
    }


def test_fao_has_three_classes() -> None:
    c = _load("fao")
    assert c.class_keys() == ("fine", "medium", "coarse")


def test_usda_french_localization() -> None:
    c = _load("usda")
    assert c.class_by_key("clay").name("fr") == "argile"
    assert c.class_by_key("sand").name("fr") == "sable"


def test_usda_groups_assigned() -> None:
    c = _load("usda")
    groups = {cls.group for cls in c.classes}
    # USDA texture groups span fine → coarse
    assert {"fine", "moderately_fine", "medium", "moderately_coarse", "coarse"} <= groups


def test_hypres_reference_points() -> None:
    assert pedotri.classify(90, 5, "HYPRES") == "coarse"
    assert pedotri.classify(40, 40, "HYPRES") == "fine"
    assert pedotri.classify(5, 70, "HYPRES") == "very_fine"
    assert pedotri.classify(5, 5, "HYPRES") == "medium_fine"
    assert pedotri.classify(40, 20, "HYPRES") == "medium"


def test_geppa_reference_points() -> None:
    assert pedotri.classify(5, 70, "GEPPA") == "AA"
    assert pedotri.classify(20, 40, "GEPPA") == "AL"
    assert pedotri.classify(95, 2, "GEPPA") == "S"
    assert pedotri.classify(70, 5, "GEPPA") == "SL"


def test_embrapa_reference_points() -> None:
    assert pedotri.classify(10, 70, "EMBRAPA") == "muito_argilosa"
    assert pedotri.classify(10, 50, "EMBRAPA") == "argilosa"
    assert pedotri.classify(40, 25, "EMBRAPA") == "media"
    assert pedotri.classify(90, 5, "EMBRAPA") == "arenosa"


def test_ka5_reference_points() -> None:
    # KA5 ships the full 31-class subdivision.
    assert pedotri.classify(95, 2, "KA5") == "Ss"  # pure sand
    assert pedotri.classify(10, 80, "KA5") == "Tt"  # pure clay
    assert pedotri.classify(5, 5, "KA5") == "Uu"  # pure silt
    assert pedotri.classify(60, 15, "KA5") == "Sl4"  # strongly loamy sand
    assert pedotri.classify(15, 50, "KA5") == "Tu2"  # weakly silty clay
    assert pedotri.classify(35, 28, "KA5") == "Lt2"  # weakly clayey loam


def test_ka5_has_31_classes() -> None:
    c = _load("ka5")
    assert len(c.classes) == 31


def test_jamagne_distinct_from_geppa() -> None:
    # Jamagne 1967 has no AA class; clay > 45 % is just A.
    j = _load("jamagne")
    g = _load("geppa")
    j_keys = set(j.class_keys())
    g_keys = set(g.class_keys())
    assert "AA" in g_keys
    assert "AA" not in j_keys
    # Both should classify a heavy-clay point, but to different keys.
    assert pedotri.classify(5, 70, "JAMAGNE") == "A"
    assert pedotri.classify(5, 70, "GEPPA") == "AA"


def test_kachinsky_is_one_dimensional() -> None:
    c = _load("kachinsky")
    assert c.axes == ("physical_clay",)
    assert len(c.classes) == 9


def test_kachinsky_classify_positional() -> None:
    assert pedotri.classify(3, "KACHINSKY") == "loose_sand"
    assert pedotri.classify(15, "KACHINSKY") == "sandy_loam"
    assert pedotri.classify(35, "KACHINSKY") == "medium_loam"
    assert pedotri.classify(70, "KACHINSKY") == "medium_clay"
    assert pedotri.classify(100, "KACHINSKY") == "heavy_clay"


def test_kachinsky_classify_array() -> None:
    assert pedotri.classify([3, 35, 90], "KACHINSKY") == [
        "loose_sand",
        "medium_loam",
        "heavy_clay",
    ]


def test_kachinsky_classify_keyword_axis() -> None:
    assert pedotri.classify(physical_clay=15, classification="KACHINSKY") == "sandy_loam"


def test_kachinsky_default_locale_is_russian() -> None:
    c = _load("kachinsky")
    assert c.default_locale == "ru"
    assert c.class_by_key("sandy_loam").name("ru") == "супесь"


def test_kachinsky_detailed_distance_to_interval_edge() -> None:
    # PC=15 sits at the midpoint of [10, 20); distance to nearest edge = 5.
    result = pedotri.classify(15, "KACHINSKY", detailed=True)
    assert result.key == "sandy_loam"
    assert result.distance == 5.0


def test_rus2004_has_six_classes() -> None:
    c = _load("rus2004")
    assert c.axes == ("physical_clay",)
    assert len(c.classes) == 6


def test_rus2004_reference_points() -> None:
    # Six-class collapse of the steppe-variant Kachinsky table.
    assert pedotri.classify(5, "RUS2004") == "sandy"
    assert pedotri.classify(15, "RUS2004") == "sandy_loam"
    assert pedotri.classify(25, "RUS2004") == "light_loam"
    assert pedotri.classify(35, "RUS2004") == "medium_loam"
    assert pedotri.classify(45, "RUS2004") == "heavy_loam"
    assert pedotri.classify(70, "RUS2004") == "clay"
    assert pedotri.classify(95, "RUS2004") == "clay"


def test_rus2004_default_locale_is_russian() -> None:
    c = _load("rus2004")
    assert c.default_locale == "ru"
    assert c.class_by_key("sandy").name("ru") == "песчаная"
    assert c.class_by_key("clay").name("ru") == "глинистая"


def test_rus2004_is_strict_coarsening_of_kachinsky() -> None:
    """Every RUS2004 boundary must coincide with a KACHINSKY boundary.

    RUS2004 is a six-class collapse of the nine-class KACHINSKY scheme
    (loose+cohesive sand → 'sandy', the three clay classes → 'clay').
    Boundary drift between the two would silently produce inconsistent
    results between users picking one or the other.
    """
    rus = _load("rus2004")
    kach = _load("kachinsky")
    rus_edges = {edge for cls in rus.classes for edge in (cls.interval or ())}
    kach_edges = {edge for cls in kach.classes for edge in (cls.interval or ())}
    # Every RUS2004 boundary must be present in KACHINSKY.
    assert rus_edges <= kach_edges


def test_geppa_default_locale_is_french() -> None:
    c = _load("geppa")
    assert c.default_locale == "fr"
    # When no locale is passed but detailed=True, French should be used
    assert c.class_by_key("AA").name("fr") == "argile lourde"


def test_embrapa_default_locale_is_portuguese() -> None:
    c = _load("embrapa")
    assert c.default_locale == "pt"
    assert c.class_by_key("muito_argilosa").name("pt") == "muito argilosa"


def test_ka5_default_locale_is_german() -> None:
    c = _load("ka5")
    assert c.default_locale == "de"
    assert c.class_by_key("Ss").name("de") == "Reinsand"
    assert c.class_by_key("Tt").name("de") == "Reinton"


# --- Northcote (Australia) ----------------------------------------------


def test_northcote_reference_points() -> None:
    # Distinctive feature is the fine clay subdivision (HC..LC).
    assert pedotri.classify(5, 65, "NORTHCOTE") == "HC"
    assert pedotri.classify(10, 55, "NORTHCOTE") == "MHC"
    assert pedotri.classify(10, 47, "NORTHCOTE") == "MC"
    assert pedotri.classify(10, 42, "NORTHCOTE") == "LMC"
    assert pedotri.classify(10, 37, "NORTHCOTE") == "LC"
    assert pedotri.classify(95, 2, "NORTHCOTE") == "S"


def test_northcote_has_16_classes() -> None:
    c = _load("northcote")
    assert len(c.classes) == 16


# --- PTG (Poland) -------------------------------------------------------


@pytest.mark.parametrize(
    ("sand", "clay", "key"),
    [
        (96, 2, "pl"),
        (89, 4, "ps"),
        (80, 5, "pg"),
        (73, 12, "gp"),
        (52, 4, "gp"),
        (60, 10, "gl"),
        (60, 25, "gpi"),
        (40, 20, "gz"),
        (30, 32, "gi"),
        (10, 32, "gpyi"),
        (28, 8, "pyg"),
        (8, 6, "pyz"),
        (15, 20, "pyi"),
        (52, 42, "ip"),
        (8, 46, "ipy"),
        (29, 46, "iz"),
        (10, 70, "ic"),
        # Table 2 assigns equality to one side of each shared edge.
        (94, 4, "pl"),  # silt + 2 * clay = 10
        (88, 6, "ps"),  # silt + 1.5 * clay = 15
        (75, 5, "pg"),  # silt + 2 * clay = 30
        (65, 12, "gp"),  # 65% sand
        (52, 15, "gl"),  # 52% sand
        (50, 22, "gpi"),  # 28% silt
        (45, 40, "ip"),  # 45% sand
        (10, 50, "iz"),  # 40% silt
    ],
)
def test_ptg_table_2_subgroups(sand: float, clay: float, key: str) -> None:
    assert pedotri.classify(sand, clay, "PTG") == key


def test_ptg_default_locale_is_polish() -> None:
    c = _load("ptg")
    assert c.default_locale == "pl"
    assert c.class_by_key("pl").name("pl") == "piasek luźny"
    assert c.class_by_key("ps").name("pl") == "piasek słabogliniasty"
    assert c.class_by_key("pg").name("pl") == "piasek gliniasty"


def test_ptg_legacy_reproduces_six_group_outputs() -> None:
    assert pedotri.classify([95, 75, 60, 30, 30, 10], [2, 5, 20, 20, 40, 70], "PTG_LEGACY") == [
        "pl",
        "ps",
        "gp",
        "gl",
        "gc",
        "i",
    ]


def test_international_tal_sandy_loam_at_previous_coverage_gap() -> None:
    # Inside TAL's sandy loam polygon, just above the loamy sand edge.
    assert pedotri.classify(83.1375, 9.25, "INTERNATIONAL") == "sandy_loam"


# --- China (GB/T 17296) -------------------------------------------------


def test_china_reference_points() -> None:
    assert pedotri.classify(95, 2, "CHINA") == "sha_tu"
    assert pedotri.classify(75, 10, "CHINA") == "sha_rang"
    assert pedotri.classify(50, 15, "CHINA") == "rang"
    assert pedotri.classify(10, 10, "CHINA") == "fen_rang"
    assert pedotri.classify(30, 30, "CHINA") == "nian_rang"
    assert pedotri.classify(10, 50, "CHINA") == "nian_tu"


def test_china_default_locale_is_chinese() -> None:
    c = _load("china")
    assert c.default_locale == "zh"
    assert c.class_by_key("sha_tu").name("zh") == "砂土"
    assert c.class_by_key("nian_tu").name("zh") == "黏土"


# --- Avery (UK Soil Survey 1980) ----------------------------------------


def test_avery_polygons_track_usda() -> None:
    # Avery 1980 uses USDA's geometric boundaries; the same sample must
    # classify into the corresponding class under either scheme.
    pairs = [
        ("clay", "C"),
        ("sandy_clay_loam", "SCL"),
        ("sand", "S"),
        ("loam", "L"),
        ("silt_loam", "ZL"),
    ]
    samples = [(13, 50), (60, 20), (95, 2), (40, 15), (20, 15)]
    for sand, clay in samples:
        u = pedotri.classify(sand, clay, "USDA")
        a = pedotri.classify(sand, clay, "AVERY")
        for usda_cls, avery_cls in pairs:
            if u == usda_cls:
                assert a == avery_cls, f"({sand}, {clay}): USDA {u!r} vs AVERY {a!r}"


def test_avery_has_twelve_classes() -> None:
    c = _load("avery")
    assert len(c.classes) == 12
