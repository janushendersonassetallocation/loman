"""Interactive notebook UI for Loman computations.

The graph builder and view model work without the optional widget stack.
Requesting ComputationWidget loads the UI dependencies.
"""

from typing import TYPE_CHECKING

from .builder import GraphBuildError

if TYPE_CHECKING:
    from .widget import ComputationWidget

__all__ = ["ComputationWidget", "GraphBuildError"]


def __getattr__(name: str) -> type:
    """Load the notebook widget only when requested."""
    if name == "ComputationWidget":
        from .widget import ComputationWidget

        return ComputationWidget
    raise AttributeError(name)
