from pathlib import Path

import yaml

REQUIRED = {"name", "description", "formula", "tables", "grain", "unit", "notes"}


def load_metrics():
    return yaml.safe_load(Path("docs/metrics.yaml").read_text())["metrics"]


def test_every_metric_has_all_fields():
    for metric in load_metrics():
        missing = REQUIRED - metric.keys()
        assert not missing, f"{metric.get('name')} is missing {missing}"


def test_metric_names_are_unique():
    names = [m["name"] for m in load_metrics()]
    assert len(names) == len(set(names))