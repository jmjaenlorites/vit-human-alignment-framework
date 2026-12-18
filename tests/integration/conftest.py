"""Integration-test configuration.

Several integration tests run on small local copies of the benchmark datasets
(``tests/data``) or on MIT1003. Those datasets are not redistributed (for instance in
the review artifact), so the tests that need them are skipped when the data are absent
instead of failing.
"""

from pathlib import Path

import pytest

from src.dataset_loaders.saliency import SaliencyMIT1003DatasetLoader


TEST_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOCAL_DATA_MODULES = {
    "test_perceptual_calculators",
    "test_runner_jax_e2e",
    "test_runner_json_e2e",
    "test_runner_timm_e2e",
}
MIT1003_MODULES = {"test_saliency_calculator"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    missing = {}
    if not (TEST_DATA_DIR / "levels").exists():
        missing.update(
            dict.fromkeys(LOCAL_DATA_MODULES, "local test datasets (tests/data) are not available")
        )
    if not Path(SaliencyMIT1003DatasetLoader.DATASET_PATH).exists():
        missing.update(dict.fromkeys(MIT1003_MODULES, "MIT1003 is not available at its default path"))
    for item in items:
        reason = missing.get(item.module.__name__.rsplit(".", 1)[-1])
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
