"""Build the Denton Thermal Risk Vulnerability Index from 110 census block groups.

Usage: python build_trvi.py indicators.csv scores.csv [--places places.csv --blocks blocks.csv]
Use one row per bg_geoid (12 digits) with the fields in DIRECTIONS. Supply shares
as fractions and population_age_25_plus as a count. The five PLACES fields can
be supplied as harmonized fractions or calculated from the two optional files.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# Field order breaks ties when correlated indicators have identical variance.
DIRECTIONS = {
    "public_college_or_graduate_enrollment": 1,
    "population_age_25_plus": -1,
    "bachelors_degree_or_higher": -1,
    "bachelors_degree_only": -1,
    "high_school_graduate_or_equivalent": 1,
    "owner_occupied_housing": -1,
    "renter_population_in_structures_with_5_plus_units": 1,
    "gross_rent_800_to_999": 1,
    "households_with_interest_dividends_or_net_rental_income": -1,
    "householder_moved_in_2000_to_2009": -1,
    "householder_moved_in_2021_or_later": 1,
    "cholesterol_screening": -1,
    "any_disability": 1,
    "antihypertensive_medication_use": -1,
    "lack_of_health_insurance_age_18_to_64": 1,
    "no_leisure_time_physical_activity": 1,
    "children_living_with_single_parent": 1,
    "male_management_business_financial_occupations": -1,
    "male_food_preparation_serving_occupations": 1,
    "female_food_preparation_serving_occupations": 1,
    "unemployment_age_16_plus": 1,
    "income_to_poverty_ratio_below_2": 1,
    "income_to_poverty_ratio_below_1": 1,
    "household_income_200000_or_more": -1,
    "household_income_below_10000": 1,
    "female_householder_nonfamily_households": 1,
    "male_householder_nonfamily_households": 1,
    "households_without_vehicle": 1,
    "black_or_african_american_alone": 1,
    "non_hispanic_white_alone": -1,
    "white_alone": -1,
}

PLACES_FIELDS = [
    "cholesterol_screening", "any_disability", "antihypertensive_medication_use",
    "lack_of_health_insurance_age_18_to_64", "no_leisure_time_physical_activity",
]


def harmonize_places(groups, places_file, blocks_file):
    places = pd.read_csv(places_file, dtype={"places_tract_geoid": str})
    blocks = pd.read_csv(blocks_file, dtype={"block_geoid": str, "places_tract_geoid": str})
    if not blocks["block_geoid"].str.fullmatch(r"[0-9]{15}").fillna(False).all():
        raise ValueError("Each block_geoid must have 15 digits.")
    if blocks["block_geoid"].duplicated().any():
        raise ValueError("The crosswalk must contain one row per block.")
    if set(groups["bg_geoid"]) != set(blocks["block_geoid"].str[:12]):
        raise ValueError("The ACS groups and the block crosswalk must cover the same groups.")
    for table in (places, blocks):
        if not table["places_tract_geoid"].str.fullmatch(r"[0-9]{11}").fillna(False).all():
            raise ValueError("Each PLACES tract GEOID must have 11 digits.")
    bridge = blocks.merge(places[["places_tract_geoid", *PLACES_FIELDS]],
                          on="places_tract_geoid", how="left", validate="many_to_one")
    prevalence = bridge[PLACES_FIELDS].apply(pd.to_numeric)
    if prevalence.isna().all(axis=1).any():
        raise ValueError("Missing PLACES estimates for a source tract in the crosswalk.")
    if ((prevalence < 0) | (prevalence > 100)).any().any():
        raise ValueError("Supply PLACES prevalence as percentages (0 to 100).")
    area = bridge["block_area_m2"].astype(float)
    density = bridge["population_density_per_ha"].astype(float)
    if not (np.isfinite(area) & (area > 0) & np.isfinite(density) & (density >= 0)).all():
        raise ValueError("Supply positive block areas and nonnegative population densities.")
    target_tract = bridge["block_geoid"].str[:11]
    population = density * area / 10000
    weights = population.where(population.groupby(target_tract).transform("sum") > 0, area)
    numerator = prevalence.mul(weights, axis=0).groupby(target_tract).sum()
    denominator = prevalence.notna().mul(weights, axis=0).groupby(target_tract).sum()
    harmonized = numerator.div(denominator.replace(0, np.nan)) / 100
    health = harmonized.reindex(groups["bg_geoid"].str[:11])
    health.index = groups.index
    return groups.drop(columns=PLACES_FIELDS, errors="ignore").join(health)


def build_trvi(groups):
    ids = groups["bg_geoid"]
    if (len(ids) != 110 or not ids.is_unique
            or not ids.str.fullmatch(r"[0-9]{12}").fillna(False).all()):
        raise ValueError("Expected 110 unique, 12-digit block-group GEOIDs.")
    values = groups[list(DIRECTIONS)].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)
    if (values.nunique() < 2).any():
        raise ValueError("Each indicator needs at least two distinct observed values.")
    aligned = values.fillna(values.median()).mul(pd.Series(DIRECTIONS), axis="columns")

    # Average-linkage clusters at |r| = 0.95; keep the highest raw variance.
    distance = 1 - aligned.corr().abs().to_numpy()
    np.fill_diagonal(distance, 0)
    clusters = fcluster(linkage(squareform(distance, checks=False), method="average"),
                        t=1 - 0.95, criterion="distance")
    variance = aligned.var()
    retained = [variance[clusters == group].idxmax() for group in np.unique(clusters)]

    while True:
        z = StandardScaler().fit_transform(aligned[retained])
        model = PCA(svd_solver="full").fit(z)
        pc1 = model.transform(z)[:, 0]
        loadings = np.abs(model.components_[0]) * np.sqrt(model.explained_variance_[0])
        weakest = int(np.argmin(loadings))
        if loadings[weakest] >= 0.10 or len(retained) <= 2:
            break
        retained.pop(weakest)

    # Orient PC1 against the mean of the direction-aligned, unstandardized inputs.
    orientation = np.corrcoef(pc1, aligned[retained].mean(axis=1))[0, 1]
    if not np.isfinite(orientation) or orientation == 0:
        raise ValueError("The data do not identify the direction of PC1.")
    pc1 *= np.sign(orientation)
    scores = pd.DataFrame({"bg_geoid": ids, "PC1_score": pc1,
                           "TRVI": 100 * (pc1 - pc1.min()) / np.ptp(pc1)})
    return scores, len(retained), model.explained_variance_ratio_[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("indicators", type=Path, help="Block-group ACS and harmonized PLACES CSV")
    parser.add_argument("scores", type=Path, help="Output CSV for PC1 and TRVI scores")
    parser.add_argument("--places", type=Path, help="CDC PLACES tract CSV with places_tract_geoid "
                        "and the five PLACES_FIELDS columns in percent")
    parser.add_argument("--blocks", type=Path, help="Census block crosswalk CSV with block_geoid, "
                        "places_tract_geoid, block_area_m2 and population_density_per_ha")
    args = parser.parse_args()
    if bool(args.places) != bool(args.blocks):
        parser.error("Use --places and --blocks together.")
    groups = pd.read_csv(args.indicators, dtype={"bg_geoid": str})
    if args.places:
        groups = harmonize_places(groups, args.places, args.blocks)
    scores, n_indicators, variance = build_trvi(groups)
    scores.sort_values("bg_geoid").to_csv(args.scores, index=False)
    print(f"{n_indicators} indicators, PC1 explained variance {variance:.4%}")


if __name__ == "__main__":
    main()
