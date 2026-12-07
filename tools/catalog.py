"""Tools exposed by the Docker SWE trajectory service."""

TOOLSETS = {
    "terminal": ("terminal", "process"),
    "file": ("read_file", "search_files", "write_file", "patch"),
}


def validate_toolset(name):
    return name in TOOLSETS


def selected_tools(enabled=None, disabled=None):
    names = set(TOOLSETS if enabled is None else enabled)
    names.difference_update(disabled or ())
    return {tool for name in names for tool in TOOLSETS.get(name, ())}


def validate_distribution(name: str) -> bool:
    return name == "terminal_only"


def sample_toolsets_from_distribution(distribution_name: str) -> list[str]:
    if not validate_distribution(distribution_name):
        raise ValueError(f"Unknown distribution: {distribution_name}")
    return list(TOOLSETS)
