"""Numerical statistics for 5G drive-test and engineering tables."""

from functools import partial

import pandas as pd
import numpy as np


def get_resource_allocation(drive_df):

    rb_column = (
        "5G KPI PCell Layer1 DL RB Num (Including 0)"
    )

    throughput_column = (
        "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
    )

    rb = pd.to_numeric(
        drive_df[rb_column],
        errors="coerce"
    )

    throughput = pd.to_numeric(
        drive_df[throughput_column],
        errors="coerce"
    )

    # Identify low-throughput measurements.
    low_mask = throughput < 600

    low_rb = rb[low_mask]

    def safe_mean(values):
        if values.notna().any():
            return round(float(values.mean()), 4)
        return None

    return {
        "mean_rb": safe_mean(rb),

        "low_throughput_mean_rb":
            safe_mean(low_rb),

        "samples_below_160":
            int((rb < 160).sum()),

        "low_throughput_samples":
            int(low_mask.sum()),

        "valid_rb_samples":
            int(rb.notna().sum()),

        "valid_low_throughput_rb_samples":
            int(low_rb.notna().sum()),

        "total_samples":
            len(drive_df)
    }


def get_speed_statistics(drive_df):

    speed_column = "GPS Speed (km/h)"

    throughput_column = (
        "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
    )

    speed = pd.to_numeric(
        drive_df[speed_column],
        errors="coerce"
    )

    throughput = pd.to_numeric(
        drive_df[throughput_column],
        errors="coerce"
    )

    low_mask = throughput < 600

    low_speed = speed[low_mask]

    valid_count = int(speed.notna().sum())

    high_speed_count = int((speed > 40).sum())

    def safe_mean(values):
        if values.notna().any():
            return round(float(values.mean()), 4)
        return None

    return {
        "mean_speed": safe_mean(speed),

        "max_speed": (
            float(speed.max())
            if valid_count > 0
            else None
        ),

        "low_throughput_mean_speed":
            safe_mean(low_speed),

        "samples_above_40":
            high_speed_count,

        "fraction_above_40": (
            round(high_speed_count / valid_count, 4)
            if valid_count > 0
            else None
        ),

        "low_throughput_samples":
            int(low_mask.sum()),

        "valid_speed_samples":
            valid_count,

        "valid_low_throughput_speed_samples":
            int(low_speed.notna().sum()),

        "total_samples":
            len(drive_df)
    }

def get_handover_statistics(drive_df):

    pci_column = "5G KPI PCell RF Serving PCI"

    throughput_column = (
        "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
    )

    pci = pd.to_numeric(
        drive_df[pci_column],
        errors="coerce"
    )

    throughput = pd.to_numeric(
        drive_df[throughput_column],
        errors="coerce"
    )

    previous_pci = pci.shift(1)

    # Both consecutive PCI measurements must be valid.
    valid_pairs = (
        pci.notna()
        & previous_pci.notna()
    )

    # Identify serving PCI changes.
    change_mask = (
        valid_pairs
        & (pci != previous_pci)
    )

    stable_mask = (
        valid_pairs
        & (pci == previous_pci)
    )

    num_changes = int(change_mask.sum())

    num_valid_pairs = int(valid_pairs.sum())

    change_throughput = throughput[change_mask]

    stable_throughput = throughput[stable_mask]

    def safe_mean(values):
        if values.notna().any():
            return round(float(values.mean()), 4)
        return None

    return {
        "serving_pci_changes":
            num_changes,

        "unique_serving_pcis":
            int(pci.nunique()),

        "pci_change_fraction": (
            round(num_changes / num_valid_pairs, 4)
            if num_valid_pairs > 0
            else None
        ),

        "mean_throughput_at_change":
            safe_mean(change_throughput),

        "mean_throughput_without_change":
            safe_mean(stable_throughput),

        "low_throughput_at_change":
            int((change_throughput < 600).sum()),

        "valid_change_throughput_samples":
            int(change_throughput.notna().sum()),

        "valid_stable_throughput_samples":
            int(stable_throughput.notna().sum()),

        "valid_transition_pairs":
            num_valid_pairs,

        "valid_pci_samples":
            int(pci.notna().sum()),

        "total_samples":
            len(drive_df)
    }


def get_pci_statistics(
    drive_df,
    neighbor_pci_columns,
    neighbor_rsrp_columns
):
    serving_column = "5G KPI PCell RF Serving PCI"

    throughput_column = (
        "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
    )

    if len(neighbor_pci_columns) != len(neighbor_rsrp_columns):
        raise ValueError("PCI and RSRP columns must correspond")

    # [N, 1]
    serving_pci = pd.to_numeric(
        drive_df[serving_column],
        errors="coerce"
    ).to_numpy(dtype=float)[:, None]

    # [N, K]
    neighbor_pci = drive_df[
        neighbor_pci_columns
    ].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    # [N, K]
    neighbor_rsrp = drive_df[
        neighbor_rsrp_columns
    ].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    # [N]
    throughput = pd.to_numeric(
        drive_df[throughput_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    # [N, K]
    valid_pairs = (
        np.isfinite(serving_pci)
        & np.isfinite(neighbor_pci)
    )

    # [N, K]
    mod30_matches = (
        valid_pairs
        & ((serving_pci % 30) == (neighbor_pci % 30))
    )

    # [N]
    valid_rows = valid_pairs.any(axis=1)

    # [N]
    matching_rows = mod30_matches.any(axis=1)

    # [N]
    non_matching_rows = (
        valid_rows & ~matching_rows
    )

    num_matches = int(mod30_matches.sum())
    num_valid_pairs = int(valid_pairs.sum())

    num_matching_rows = int(matching_rows.sum())
    num_valid_rows = int(valid_rows.sum())

    matching_rsrp = neighbor_rsrp[
        mod30_matches & np.isfinite(neighbor_rsrp)
    ]

    matching_throughput = throughput[matching_rows]

    non_matching_throughput = throughput[
        non_matching_rows
    ]

    def safe_mean(values):
        values = values[np.isfinite(values)]

        if values.size == 0:
            return None

        return round(float(values.mean()), 4)

    def safe_fraction(numerator, denominator):
        if denominator == 0:
            return None

        return round(numerator / denominator, 4)

    return {
        "mod30_matching_neighbors":
            num_matches,

        "valid_neighbor_pairs":
            num_valid_pairs,

        "mod30_match_fraction":
            safe_fraction(num_matches, num_valid_pairs),

        "samples_with_mod30_match":
            num_matching_rows,

        "fraction_samples_with_mod30_match":
            safe_fraction(num_matching_rows, num_valid_rows),

        "mean_throughput_with_match":
            safe_mean(matching_throughput),

        "mean_throughput_without_match":
            safe_mean(non_matching_throughput),

        "mean_matching_neighbor_rsrp":
            safe_mean(matching_rsrp),

        "strongest_matching_neighbor_rsrp": (
            float(matching_rsrp.max())
            if matching_rsrp.size > 0
            else None
        ),

        "valid_matching_rsrp_samples":
            int(matching_rsrp.size),

        "valid_comparison_samples":
            num_valid_rows,

        "total_samples":
            len(drive_df)
    }


def create_tool_registry(
    drive_df,
    engineering_df
):

    neighbor_pci_columns = [
        f"Measurement PCell Neighbor Cell Top Set(Cell Level) Top {i} PCI"
        for i in range(1, 6)
    ]

    neighbor_rsrp_columns = [
        f"Measurement PCell Neighbor Cell Top Set(Cell Level) Top {i} Filtered Tx BRSRP [dBm]"
        for i in range(1, 6)
    ]

    registry = {

        "get_resource_allocation": partial(
            get_resource_allocation,
            drive_df=drive_df
        ),

        "get_speed_statistics": partial(
            get_speed_statistics,
            drive_df=drive_df
        ),

        "get_handover_statistics": partial(
            get_handover_statistics,
            drive_df=drive_df
        ),

        "get_pci_statistics": partial(
            get_pci_statistics,
            drive_df=drive_df,
            neighbor_pci_columns=neighbor_pci_columns,
            neighbor_rsrp_columns=neighbor_rsrp_columns
        ),

        "get_coverage_statistics": partial(
            get_coverage_statistics,
            drive_df=drive_df,
            engineering_df=engineering_df
        ),

        "get_neighbor_signal_statistics": partial(
            get_neighbor_signal_statistics,
            drive_df=drive_df,
            engineering_df=engineering_df,
            neighbor_pci_columns=neighbor_pci_columns,
            neighbor_rsrp_columns=neighbor_rsrp_columns
        )
    }

    return registry

def haversine_distance(
    lat1,
    lon1,
    lat2,
    lon2
):
    earth_radius_km = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    c = 2 * np.arcsin(np.sqrt(a))

    return earth_radius_km * c

def get_coverage_statistics(
    drive_df,
    engineering_df
):
    serving_column = "5G KPI PCell RF Serving PCI"

    throughput_column = (
        "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
    )

    rsrp_column = (
        "5G KPI PCell RF Serving SS-RSRP [dBm]"
    )

    # 1. Prepare engineering lookup
    engineering = engineering_df.copy()

    numeric_columns = [
        "PCI",
        "Latitude",
        "Longitude",
        "Mechanical Downtilt"
    ]

    for column in numeric_columns:

        engineering[column] = pd.to_numeric(
            engineering[column],
            errors="coerce"
        )

    engineering = engineering.dropna(
        subset=["PCI"]
    )

    duplicate_mask = engineering["PCI"].duplicated(
        keep=False
    )

    ambiguous_pcis = engineering.loc[
        duplicate_mask, "PCI"
    ].unique()

    engineering = engineering.loc[
        ~duplicate_mask
    ]

    lookup = engineering.set_index("PCI")

    # 2. Extract drive-test measurements
    serving_pci = pd.to_numeric(
        drive_df[serving_column],
        errors="coerce"
    )

    vehicle_lat = pd.to_numeric(
        drive_df["Latitude"],
        errors="coerce"
    )

    vehicle_lon = pd.to_numeric(
        drive_df["Longitude"],
        errors="coerce"
    )

    throughput = pd.to_numeric(
        drive_df[throughput_column],
        errors="coerce"
    )

    serving_rsrp = pd.to_numeric(
        drive_df[rsrp_column],
        errors="coerce"
    )

    # 3. Join serving cells by PCI
    cell_lat = serving_pci.map(
        lookup["Latitude"]
    )

    cell_lon = serving_pci.map(
        lookup["Longitude"]
    )

    mechanical_tilt = serving_pci.map(
        lookup["Mechanical Downtilt"]
    )

    matched_mask = serving_pci.isin(
        lookup.index
    )

    # 4. Compute Haversine distance
    distance_km = pd.Series(
        haversine_distance(
            vehicle_lat.to_numpy(dtype=float),
            vehicle_lon.to_numpy(dtype=float),
            cell_lat.to_numpy(dtype=float),
            cell_lon.to_numpy(dtype=float)
        ),
        index=drive_df.index
    )

    # 5. Create diagnostic masks
    low_tp_mask = throughput < 600

    far_mask = distance_km > 1.0

    valid_distance_mask = distance_km.notna()

    # 6. Aggregate valid measurements
    def safe_mean(values):

        if values.notna().any():
            return round(float(values.mean()), 4)

        return None

    def safe_max(values):

        if values.notna().any():
            return round(float(values.max()), 4)

        return None


    return {
        "mean_serving_distance_km":
            safe_mean(distance_km),

        "max_serving_distance_km":
            safe_max(distance_km),

        "low_tp_mean_distance_km":
            safe_mean(distance_km[low_tp_mask]),

        "samples_beyond_1km":
            int(far_mask.sum()),

        "low_tp_samples_beyond_1km":
            int((far_mask & low_tp_mask).sum()),

        "mean_mechanical_downtilt":
            safe_mean(mechanical_tilt),

        "max_mechanical_downtilt":
            safe_max(mechanical_tilt),

        "low_tp_mean_mechanical_downtilt":
            safe_mean(mechanical_tilt[low_tp_mask]),

        "mean_serving_rsrp":
            safe_mean(serving_rsrp),

        "low_tp_mean_serving_rsrp":
            safe_mean(serving_rsrp[low_tp_mask]),

        "mean_rsrp_beyond_1km":
            safe_mean(serving_rsrp[far_mask]),

        "matched_engineering_samples":
            int(matched_mask.sum()),

        "valid_distance_samples":
            int(valid_distance_mask.sum()),

        "valid_mechanical_tilt_samples":
            int(mechanical_tilt.notna().sum()),

        "ambiguous_engineering_pcis":
            int(len(ambiguous_pcis)),

        "low_throughput_samples":
            int(low_tp_mask.sum()),

        "total_samples":
            len(drive_df)
    }

def get_neighbor_signal_statistics(
    drive_df,
    engineering_df,
    neighbor_pci_columns,
    neighbor_rsrp_columns
):

    serving_pci_column = (
        "5G KPI PCell RF Serving PCI"
    )

    serving_rsrp_column = (
        "5G KPI PCell RF Serving SS-RSRP [dBm]"
    )

    throughput_column = (
        "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
    )

    if len(neighbor_pci_columns) != len(neighbor_rsrp_columns):
        raise ValueError("PCI and RSRP columns must correspond")

    # 1. Extract drive-test measurements
    serving_pci = pd.to_numeric(
        drive_df[serving_pci_column],
        errors="coerce"
    ).to_numpy(dtype=float)[:, None]

    serving_rsrp = pd.to_numeric(
        drive_df[serving_rsrp_column],
        errors="coerce"
    ).to_numpy(dtype=float)[:, None]

    neighbor_pci = drive_df[
        neighbor_pci_columns
    ].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    neighbor_rsrp = drive_df[
        neighbor_rsrp_columns
    ].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    throughput = pd.to_numeric(
        drive_df[throughput_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    # 2. Compare serving and neighboring signal strengths
    valid_pairs = (
        np.isfinite(serving_pci)
        & np.isfinite(neighbor_pci)
        & np.isfinite(serving_rsrp)
        & np.isfinite(neighbor_rsrp)
        & (serving_pci != neighbor_pci)
    )

    signal_difference = (
        neighbor_rsrp - serving_rsrp
    )

    stronger_mask = (
        valid_pairs
        & (signal_difference > 0)
    )

    comparable_mask = (
        valid_pairs
        & (np.abs(signal_difference) <= 3)
    )

    valid_rows = valid_pairs.any(axis=1)

    stronger_rows = stronger_mask.any(axis=1)

    comparable_rows = comparable_mask.any(axis=1)

    no_stronger_rows = (
        valid_rows & ~stronger_rows
    )

    low_tp_rows = throughput < 600

    # 3. Prepare engineering lookup
    engineering = engineering_df.copy()

    for column in ["PCI", "Latitude", "Longitude"]:

        engineering[column] = pd.to_numeric(
            engineering[column],
            errors="coerce"
        )

    engineering = engineering.dropna(
        subset=["PCI"]
    )

    engineering = engineering.loc[
        ~engineering["PCI"].duplicated(keep=False)
    ]

    lookup = engineering.set_index("PCI")

    # 4. Join PCI coordinates
    serving_lat = pd.Series(
        serving_pci.ravel()
    ).map(
        lookup["Latitude"]
    ).to_numpy(dtype=float)[:, None]

    serving_lon = pd.Series(
        serving_pci.ravel()
    ).map(
        lookup["Longitude"]
    ).to_numpy(dtype=float)[:, None]

    neighbor_lat = pd.Series(
        neighbor_pci.ravel()
    ).map(
        lookup["Latitude"]
    ).to_numpy(dtype=float).reshape(
        neighbor_pci.shape
    )

    neighbor_lon = pd.Series(
        neighbor_pci.ravel()
    ).map(
        lookup["Longitude"]
    ).to_numpy(dtype=float).reshape(
        neighbor_pci.shape
    )

    # 5. Calculate serving-to-neighbor cell distance
    cell_distance_km = haversine_distance(
        serving_lat,
        serving_lon,
        neighbor_lat,
        neighbor_lon
    )

    valid_geo_pairs = (
        valid_pairs
        & np.isfinite(cell_distance_km)
    )

    # Exploratory separation threshold: 50 m.
    separated_mask = (
        valid_geo_pairs
        & (cell_distance_km > 0.05)
    )

    separated_comparable_mask = (
        separated_mask
        & comparable_mask
    )

    separated_comparable_rows = (
        separated_comparable_mask.any(axis=1)
    )

    # 6. Aggregate valid measurements
    def safe_mean(values):

        values = values[np.isfinite(values)]

        if values.size:
            return round(float(values.mean()), 4)

        return None

    def safe_max(values):

        values = values[np.isfinite(values)]

        if values.size:
            return round(float(values.max()), 4)

        return None

    def safe_fraction(numerator, denominator):

        if denominator:
            return round(numerator / denominator, 4)

        return None

    num_valid_rows = int(valid_rows.sum())

    num_stronger_rows = int(stronger_rows.sum())


    return {
        "stronger_neighbor_pairs":
            int(stronger_mask.sum()),

        "samples_with_stronger_neighbor":
            num_stronger_rows,

        "fraction_samples_with_stronger_neighbor":
            safe_fraction(
                num_stronger_rows,
                num_valid_rows
            ),

        "max_neighbor_signal_advantage_db":
            safe_max(signal_difference[valid_pairs]),

        "mean_positive_signal_advantage_db":
            safe_mean(signal_difference[stronger_mask]),

        "low_tp_samples_with_stronger_neighbor":
            int((low_tp_rows & stronger_rows).sum()),

        "mean_tp_with_stronger_neighbor":
            safe_mean(throughput[stronger_rows]),

        "mean_tp_without_stronger_neighbor":
            safe_mean(throughput[no_stronger_rows]),

        "comparable_signal_pairs":
            int(comparable_mask.sum()),

        "samples_with_comparable_signal":
            int(comparable_rows.sum()),

        "geographically_separated_pairs":
            int(separated_mask.sum()),

        "separated_comparable_signal_pairs":
            int(separated_comparable_mask.sum()),

        "samples_with_separated_comparable_signal":
            int(separated_comparable_rows.sum()),

        "low_tp_samples_with_separated_comparable_signal":
            int(
                (
                    low_tp_rows
                    & separated_comparable_rows
                ).sum()
            ),

        "mean_separated_comparable_distance_km":
            safe_mean(
                cell_distance_km[
                    separated_comparable_mask
                ]
            ),

        "valid_neighbor_pairs":
            int(valid_pairs.sum()),

        "valid_geographical_pairs":
            int(valid_geo_pairs.sum()),

        "valid_comparison_samples":
            num_valid_rows,

        "total_samples":
            len(drive_df)
    }
