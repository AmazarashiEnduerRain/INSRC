"""New C5 choices freeze identities; old omitted fields keep their prior contracts."""

from dataclasses import replace
from pathlib import Path

import pytest

from insrc.domain.codec import ContractError
from insrc.learning.maintenance import MaintenancePolicy, MaintenancePolicyV3
from insrc.learning.reading import ReadingPolicyV3
from insrc.workflow.config import load_workflow_config


def test_maintenance_profile_is_explicit_and_legacy_defaults_replay(tmp_path: Path) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\n')
    old = load_workflow_config(path)
    assert type(old.maintenance) is MaintenancePolicy
    assert old.maintenance.top_k == 3 and old.maintenance.min_similarity == 0.5
    assert "experiment_skill_build_profile" not in old.manifest()
    path.write_text(
        '[workflow]\nprofile="fixture"\n[maintenance]\nprofile="xskill-neighborhoods/v3"\n'
    )
    new = load_workflow_config(path)
    assert type(new.maintenance) is MaintenancePolicyV3
    assert new.maintenance.incremental_min_similarity == 0.70
    assert new.maintenance.reduce_min_similarity == 0.60
    assert new.maintenance.top_k == 10
    assert old.manifest() != new.manifest()


@pytest.mark.parametrize(
    "value",
    [
        "incremental_min_similarity=0.7",
        'profile="unrecognized"',
        'profile="xskill-neighborhoods/v3"\nreduce_min_similarity=2',
    ],
)
def test_unknown_or_unversioned_thresholds_are_rejected(tmp_path: Path, value: str) -> None:
    path = tmp_path / "workflow.toml"
    path.write_text('[workflow]\nprofile="fixture"\n[maintenance]\n' + value)
    with pytest.raises(ContractError):
        load_workflow_config(path)


def test_new_fixture_composes_profiles_without_forced_refine() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/workflow.c5-v2.fixture.toml"
    config = load_workflow_config(path)
    assert isinstance(config.reading, ReadingPolicyV3)
    assert config.experiment_skill_build_profile == "after-all-batches/v1"
    assert config.manifest()["feedback_profile"] == "rollout-reference/v2"
    with pytest.raises(ContractError):
        replace(
            config,
            accumulation=replace(
                config.accumulation,
                skill_policy=replace(config.accumulation.skill_policy, final_batch=True),
            ),
        ).manifest()


def test_new_provider_example_loads_without_credentials_or_network(tmp_path: Path) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    for source, target in (
        ("workflow.c5-v2.example.toml", "workflow.toml"),
        ("adapter.example.toml", "actor.toml"),
        ("training-judge.example.toml", "training-judge.toml"),
    ):
        (tmp_path / target).write_bytes((configs / source).read_bytes())
    config = load_workflow_config(tmp_path / "workflow.toml")
    assert config.profile == "openai"
    assert config.manifest()["reading"]["schema_version"] == "insrc.reading-policy/v3"
    assert config.maintenance.top_k == 10
    assert config.training_judge is not None
