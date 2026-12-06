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
