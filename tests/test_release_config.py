import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from protocol import clean_ground_truth, read_split
import evaluate
import train

spec = importlib.util.spec_from_file_location("run_gentus", ROOT / "scripts/run_gentus.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_default_commands_use_generated_split(tmp_path, monkeypatch):
    config = runner.load_config("TUS_small")
    commands = runner.build_commands(config, tmp_path)
    for stage, command in commands.items():
        assert "--split_path" not in command
        monkeypatch.setattr(sys, "argv", command[1:])
        args = (train if stage == "train" else evaluate).parse_args()
        assert args.dataset == "TUS_small"
        assert args.split_path is None
        if stage == "train":
            assert args.output_dir == str(tmp_path)
        else:
            assert args.model_dir == str(tmp_path)
            assert args.ranked_results_output == str(tmp_path / "ranked_results.json")


def test_private_config_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    config = runner.load_config("example")
    config["split_path"] = "configs/split.json"
    (tmp_path / "configs/example.json").write_text(json.dumps(config))
    assert "split_path" not in runner.load_config("example")
    commands = runner.build_commands(runner.load_config("example", local=True), tmp_path)
    for command in commands.values():
        assert command[command.index("--split_path") + 1] == str(tmp_path / config["split_path"])


def test_saved_split_rejects_overlap(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps(dict(train_queries=["q"], test_queries=["q"], train_ratio=.8, seed=42)))
    with pytest.raises(ValueError, match="overlap"):
        read_split(path)


def test_data_checksum_rejects_wrong_version(tmp_path):
    path = tmp_path / "benchmark.pkl"
    path.write_bytes(b"wrong ground truth")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        runner.verify_file(path, "0" * 64)


def test_ground_truth_pool_restriction_is_explicit():
    truth = {"q": ["q", "a", "a", "outside_pool"]}
    assert clean_ground_truth(truth, None) == {"q": ["a", "outside_pool"]}
    assert clean_ground_truth(truth, {"a"}) == {"q": ["a"]}
