"""Importing this package registers all built-in modules."""

from rsi.modules import (  # noqa: F401
    analyze_coverage,
    analyze_llm,
    analyze_merge,
    analyze_rule,
    analyze_trajectory,
    collect,
    data_builder,
    data_collectors,
    data_curriculum,
    data_difficulty,
    data_filters,
    data_mixing,
    data_pipeline,
    data_plan,
    datasets,
    metrics,
    tool_rl_mixture,
    train_monitor,
)
