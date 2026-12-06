"""The historic terminal_only recipe includes both shell and file operations."""

from toolsets import TOOLSETS


def validate_distribution(name: str) -> bool:
    return name == "terminal_only"


def sample_toolsets_from_distribution(distribution_name: str) -> list[str]:
    if not validate_distribution(distribution_name):
        raise ValueError(f"Unknown distribution: {distribution_name}")
    return list(TOOLSETS)
