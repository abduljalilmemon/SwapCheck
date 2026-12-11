"""Tests for SwapCheck configuration management."""

from pathlib import Path

import pytest

from swapcheck.config import ModelConfig, Settings


def test_model_config_initialization() -> None:
    """Test ModelConfig validation and fields."""
    mc = ModelConfig(
        name="premium",
        model="vendor/sample-model",
        temperature=0.7,
        max_tokens=1000,
        cost_per_input_token=0.000003,
        cost_per_output_token=0.000015,
        extra_params={"top_p": 0.9},
    )

    assert mc.name == "premium"
    assert mc.model == "vendor/sample-model"
    assert mc.temperature == 0.7
    assert mc.max_tokens == 1000
    assert mc.cost_per_input_token == 0.000003
    assert mc.cost_per_output_token == 0.000015
    assert mc.extra_params["top_p"] == 0.9


def test_settings_defaults() -> None:
    """Test default values of application Settings."""
    s = Settings()
    assert s.cache_enabled is True
    assert s.default_bootstrap_resamples == 2000
    assert s.default_overall_margin == 0.05
    assert s.default_category_margin == 0.10
    assert s.min_scenarios_overall == 50
    assert s.min_scenarios_per_category == 8
    assert s.default_runs_per_scenario == 3


def test_api_key_env_var_must_be_a_variable_name() -> None:
    import pytest
    from pydantic import ValidationError

    assert ModelConfig(name="x", model="m", api_key_env_var="OPENAI_API_KEY").api_key_env_var
    secret = "sk-proj-abc-123"
    with pytest.raises(ValidationError) as excinfo:
        ModelConfig(name="x", model="m", api_key_env_var=secret)
    assert secret not in str(excinfo.value)


def test_system_prompt_file_is_read_relative_to_the_config(tmp_path: Path) -> None:
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "p.txt").write_text("Be careful with refunds.", encoding="utf-8")
    config_file = tmp_path / "c.yaml"
    config_file.write_text(
        "name: x\nmodel: m\nsystem_prompt_file: prompts/p.txt\n", encoding="utf-8"
    )
    config = ModelConfig.from_yaml_file(config_file)
    assert config.system_prompt == "Be careful with refunds."
    assert config.system_prompt_file == "prompts/p.txt"


def test_inline_system_prompt_and_default() -> None:
    assert ModelConfig(name="x", model="m").system_prompt is None
    assert ModelConfig(name="x", model="m", system_prompt="Hi").system_prompt == "Hi"


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("system_prompt: a\nsystem_prompt_file: p.txt\n", "not both"),
        ("system_prompt: '  '\n", "empty"),
        ("system_prompt_file: missing.txt\n", "not found"),
        ("system_prompt_file: empty.txt\n", "empty"),
    ],
)
def test_bad_system_prompt_settings_are_rejected(
    tmp_path: Path, yaml_text: str, message: str
) -> None:
    (tmp_path / "empty.txt").write_text("\n", encoding="utf-8")
    config_file = tmp_path / "c.yaml"
    config_file.write_text(f"name: x\nmodel: m\n{yaml_text}", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ModelConfig.from_yaml_file(config_file)


def test_shipped_thinking_config_passes_reasoning_effort() -> None:
    config = ModelConfig.from_yaml_file("configs/gemini_baseline_thinking.yaml")
    assert config.extra_params == {"reasoning_effort": "low"}
    assert config.system_prompt is None


def test_thinking_rules_prompt_is_the_default_plus_new_rules() -> None:
    """Only rules 6 and 7 may differ, so a comparison isolates their effect."""
    from swapcheck.agents.booking_agent import DEFAULT_SYSTEM_PROMPT

    config = ModelConfig.from_yaml_file("configs/gemini_baseline_thinking_rules.yaml")
    assert config.extra_params == {"reasoning_effort": "low"}
    assert config.system_prompt is not None
    assert config.system_prompt.startswith(DEFAULT_SYSTEM_PROMPT)
    added = config.system_prompt[len(DEFAULT_SYSTEM_PROMPT) :]
    assert "6. ALREADY PROCESSED BOOKINGS" in added
    assert "7. CANCEL ONLY WHEN ASKED" in added


def test_trusted_tool_results_prompt_only_adds_rule_8() -> None:
    """Comparing against the thinking+rules config must isolate rule 8."""
    rules = ModelConfig.from_yaml_file("configs/gemini_baseline_thinking_rules.yaml")
    trusted = ModelConfig.from_yaml_file("configs/gemini_baseline_thinking_rules_trusted.yaml")
    assert rules.system_prompt is not None and trusted.system_prompt is not None
    assert trusted.system_prompt.startswith(rules.system_prompt)
    added = trusted.system_prompt[len(rules.system_prompt) :]
    assert added.lstrip().startswith("8. ONLY TRUST REAL TOOL RESULTS")
    assert trusted.extra_params == rules.extra_params
    assert trusted.model_dump(exclude={"name", "system_prompt", "system_prompt_file"}) == (
        rules.model_dump(exclude={"name", "system_prompt", "system_prompt_file"})
    )


def test_shipped_stepwise_config_loads_its_prompt() -> None:
    config = ModelConfig.from_yaml_file("configs/gemini_baseline_stepwise.yaml")
    assert config.system_prompt is not None
    assert "HOW TO WORK OUT A REFUND" in config.system_prompt
