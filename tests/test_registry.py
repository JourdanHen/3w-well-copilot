"""Testes de contrato do registro extensível de eventos e schemas Pydantic."""

from well_copilot.registry import load_registry


def test_registry_covers_all_10_3w_v2_classes() -> None:
    reg = load_registry()
    assert reg.dataset_version == "2.0.0"
    assert len(reg.events) == 10
    assert len(reg.continuous_sensors) == 18
    assert len(reg.discrete_valve_states) == 9
    assert set(reg.active_events.keys()) == {0, 1, 2, 3, 8}


def test_transient_label_normalization() -> None:
    reg = load_registry()
    assert reg.normalize_label(108) == (8, True)
    assert reg.normalize_label(8) == (8, False)
    assert reg.normalize_label(0) == (0, False)
