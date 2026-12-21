"""Read-only architecture descriptors and analysis of supplied router outputs."""
from .catalog import Architecture, Catalog, Memory, Parameter, Projection, describe, identify
from .routing import Route, inspect_router

__all__ = ["Architecture", "Catalog", "Memory", "Parameter", "Projection", "Route",
           "describe", "identify", "inspect_router"]
