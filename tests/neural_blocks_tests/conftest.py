# SimpleBlock registers itself on import; tests that build it by type name from a config never
# import helpers themselves, so it is imported here for every test in this directory.
from . import helpers  # noqa: F401
