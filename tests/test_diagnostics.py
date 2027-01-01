"""CPU-only regression tests; all measurements here are synthetic."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import DATASET_REVISION, SYSTEM_PROMPT
from utils.agent_environment import DiagnosticEnvironment, execute_tool_call
from utils.agent_reward_pipeline import compute_trajectory_reward
from utils.agent_tools import (
    create_tool_registry, get_coverage_statistics, get_handover_statistics,
    get_resource_allocation, get_speed_statistics, haversine_distance,
)
from utils.data_pipeline import create_balanced_subset, format_grpo_sample, format_prompt, parse_question, split_data
from utils.metrics import compute_evaluation_metrics

ROOT = Path(__file__).resolve().parents[1]
TP = "5G KPI PCell Layer2 MAC DL Throughput [Mbps]"
RB = "5G KPI PCell Layer1 DL RB Num (Including 0)"
PCI = "5G KPI PCell RF Serving PCI"
RSRP = "5G KPI PCell RF Serving SS-RSRP [dBm]"


def synthetic_tables():
    drive = pd.DataFrame({
        TP: [900, 500, 400, 800, 750], RB: [200, 120, 100, 190, 200],
        "GPS Speed (km/h)": [20, 45, 55, 30, 35],
        PCI: [10, 10, 40, 40, 10], RSRP: [-80, -90, -95, -85, -82],
        "Latitude": [0, 0.01, 0.02, 0.002, 0],
        "Longitude": [0, 0, 0, 0, 0],
    })
    for i in range(1, 6):
        prefix = f"Measurement PCell Neighbor Cell Top Set(Cell Level) Top {i}"
        drive[f"{prefix} PCI"] = [40, 40, 10, 10, 40] if i == 1 else np.nan
        drive[f"{prefix} Filtered Tx BRSRP [dBm]"] = [-90, -84, -80, -91, -95] if i == 1 else np.nan
    engineering = pd.DataFrame({
        "gNodeB ID": ["0001", "0002"], "PCI": [10, 40],
        "Latitude": [0, 0.01], "Longitude": [0, 0],
        "Mechanical Downtilt": [35, 5],
    })
    return drive, engineering


def synthetic_question():
    drive, engineering = synthetic_tables()
    return (
        "Choose a root cause.\nUser plane drive test data as follows:\n"
        + drive.to_csv(sep="|", index=False, na_rep="-")
        + "\nEngeneering parameters data as follows:\n"
        + engineering.to_csv(sep="|", index=False, na_rep="-")
    )


class DiagnosticTests(unittest.TestCase):
    def test_parse_and_prompt(self):
        parsed = parse_question(synthetic_question())
        self.assertEqual(len(parsed["drive_test"]), 5)
        self.assertEqual(parsed["engineering"]["gNodeB ID"].iloc[0], "0001")
        sample = {"question": synthetic_question(), "answer": "C2"}
        self.assertEqual(format_prompt(sample)[-1]["content"], r"\boxed{C2}")
        self.assertEqual(len(format_grpo_sample(sample)["prompt"]), 2)
        self.assertEqual(format_prompt(sample)[0]["content"], SYSTEM_PROMPT)
        self.assertEqual(len(DATASET_REVISION), 40)

    def test_balanced_reproducible_split(self):
        df = pd.DataFrame([{"question": f"synthetic-{i}-{j}", "answer": f"C{i}"}
                           for i in range(1, 9) for j in range(10)])
        train, val = split_data(df, val_size=0.2, seed=42)
        self.assertEqual((len(train), len(val)), (64, 16))
        self.assertFalse(set(train.question) & set(val.question))
        pd.testing.assert_frame_equal(train, split_data(df, 0.2, 42)[0])
        self.assertEqual(create_balanced_subset(train, 2).answer.value_counts().tolist(), [2] * 8)

    def test_resource_and_speed(self):
        drive, _ = synthetic_tables()
        rb = get_resource_allocation(drive)
        self.assertEqual(rb["mean_rb"], 162.0)
        self.assertEqual(rb["low_throughput_mean_rb"], 110.0)
        self.assertEqual(rb["samples_below_160"], 2)
        speed = get_speed_statistics(drive)
        self.assertEqual(speed["mean_speed"], 37.0)
        self.assertEqual(speed["low_throughput_mean_speed"], 50.0)
        self.assertEqual(speed["fraction_above_40"], 0.4)
        drive.loc[2, RB] = np.nan
        self.assertEqual(get_resource_allocation(drive)["valid_rb_samples"], 4)
        self.assertEqual(get_resource_allocation(drive)["low_throughput_mean_rb"], 120.0)

    def test_handover_and_coverage(self):
        drive, engineering = synthetic_tables()
        handover = get_handover_statistics(drive)
        self.assertEqual(handover["serving_pci_changes"], 2)
        self.assertEqual(handover["valid_transition_pairs"], 4)
        self.assertAlmostEqual(haversine_distance(0, 0, 0.01, 0), 1.111949, places=5)
        coverage = get_coverage_statistics(drive, engineering)
        self.assertEqual(coverage["matched_engineering_samples"], 5)
        ambiguous = pd.concat([engineering, engineering.iloc[[0]]], ignore_index=True)
        self.assertEqual(get_coverage_statistics(drive, ambiguous)["ambiguous_engineering_pcis"], 1)

    def test_six_tools_and_environment(self):
        drive, engineering = synthetic_tables()
        registry = create_tool_registry(drive, engineering)
        self.assertEqual(len(registry), 6)
        for name, tool in registry.items():
            result = execute_tool_call(json.dumps({"tool": name}), registry)
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["observation"], tool())
            json.dumps(result, allow_nan=False)
        self.assertEqual(execute_tool_call("not JSON", registry)["error"], "invalid_json")
        self.assertEqual(execute_tool_call('{"tool":"missing"}', registry)["error"], "unknown_tool")

        env = DiagnosticEnvironment(max_turns=2)
        env.reset(synthetic_question())
        self.assertFalse(env.step('{"tool":"get_speed_statistics"}')["done"])
        transition = env.step(r"\boxed{C2}")
        self.assertTrue(transition["terminated"])
        self.assertFalse(transition["truncated"])
        self.assertEqual(env.final_answer, "C2")
        with self.assertRaises(RuntimeError):
            env.step(r"\boxed{C2}")
        env.reset(synthetic_question())
        env.step('{"tool":"get_speed_statistics"}')
        self.assertTrue(env.step('{"tool":"get_speed_statistics"}')["truncated"])

    def test_agent_reward(self):
        valid = {"final_answer": "C1", "terminated": True, "truncated": False}
        self.assertAlmostEqual(compute_trajectory_reward(valid, "C1")["reward"], 1.1)
        self.assertAlmostEqual(compute_trajectory_reward(valid, "C2")["reward"], 0.1)
        self.assertEqual(compute_trajectory_reward({**valid, "terminated": False}, "C1")["reward"], 0)

    def test_metrics_invalid_cases(self):
        results = pd.DataFrame({"ground_truth": [f"C{i}" for i in range(1, 9)],
                                "diagnostic_prediction": ["C3"] * 6 + ["C7", "C8"]})
        out = compute_evaluation_metrics(results)
        self.assertAlmostEqual(out["metrics"]["macro_f1"], (2/7 + 2)/8)
        self.assertEqual(out["confusion_matrix"].shape, (8, 9))
        self.assertEqual(out["metrics"]["num_predicted_classes"], 3)
        results.loc[6, "diagnostic_prediction"] = None
        out = compute_evaluation_metrics(results)
        self.assertAlmostEqual(out["metrics"]["macro_f1"], (2/7 + 1)/8)
        self.assertAlmostEqual(out["metrics"]["invalid_prediction_fraction"], 1/8)
        self.assertEqual(out["confusion_matrix"].loc["C7", "INVALID"], 1)

    def test_restored_metric_matches_archived_baseline(self):
        # Reconstruct labels ONLY from the published aggregate confusion counts.
        path = ROOT / "results/recorded/05_grpo_43_11_confusion_matrix_step_0.csv"
        matrix = pd.read_csv(path, index_col=0)
        records = [(truth, pred) for truth in matrix.index for pred in matrix.columns
                   for _ in range(int(matrix.loc[truth, pred]))]
        out = compute_evaluation_metrics(pd.DataFrame(records, columns=["ground_truth", "diagnostic_prediction"]))
        self.assertAlmostEqual(out["metrics"]["macro_f1"], 0.288278, places=6)
        self.assertAlmostEqual(out["metrics"]["dominant_prediction_fraction"], 176/240)
        pd.testing.assert_frame_equal(out["confusion_matrix"], matrix, check_names=False)


if __name__ == "__main__":
    unittest.main()
