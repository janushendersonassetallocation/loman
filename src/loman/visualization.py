"""Visualization tools for computation graphs using Graphviz."""

import os
import subprocess  # nosec B404
import sys
import tempfile
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import networkx as nx
import numpy as np
import pandas as pd
import pydotplus

from .consts import NodeAttributes, NodeTransformations, States
from .graph_utils import contract_node
from .nodekey import Name, NodeKey, is_pattern, match_pattern, to_nodekey

if TYPE_CHECKING:
    from .computeengine import Computation


Colormap = Callable[[float], Sequence[float]]


@runtime_checkable
class _ComputationLike(Protocol):
    """Structural stand-in for :class:`~loman.computeengine.Computation`.

    ``visualization`` is a lower layer than ``computeengine`` (which imports
    :class:`GraphView`/:class:`NodeFormatter` from here), so importing the
    top-level ``loman`` package — or ``computeengine`` — at module load would
    create an import cycle. A nested computation stored as a node value is
    instead detected structurally, by the attributes that identify a
    Computation, without importing anything from the upper layer.
    """

    dag: Any

    def add_node(self, *args: Any, **kwargs: Any) -> Any:
        """Marker method present on any Computation."""
        ...

    def compute(self, *args: Any, **kwargs: Any) -> Any:
        """Marker method present on any Computation."""
        ...


@dataclass
class Node:
    """Represents a node in the visualization graph."""

    nodekey: NodeKey
    original_nodekey: NodeKey
    data: dict[str, Any]


class NodeFormatter(ABC):
    """Abstract base class for node formatting in visualizations."""

    @abstractmethod
    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""
        # pragma: no cover

    @abstractmethod
    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format node appearance returning dict of graphviz attributes."""
        # pragma: no cover

    @staticmethod
    def create(
        cmap: dict[States | None, str] | Colormap | None = None, colors: str = "state", shapes: str | None = None
    ) -> "CompositeNodeFormatter":
        """Create a composite node formatter with specified color and shape options."""
        node_formatters: list[NodeFormatter] = [StandardLabel(), StandardGroup()]

        if isinstance(shapes, str):
            shapes = shapes.lower()
        if shapes == "type":
            node_formatters.append(ShapeByType())
        elif shapes is None:
            pass
        else:
            msg = f"{shapes} is not a valid loman shapes parameter for visualization"
            raise ValueError(msg)

        colors = colors.lower()
        if colors == "state":
            state_cmap = cmap if isinstance(cmap, dict) else None
            node_formatters.append(ColorByState(state_cmap))  # type: ignore[arg-type]
        elif colors == "timing":
            timing_cmap = None if isinstance(cmap, dict) else cmap
            node_formatters.append(ColorByTiming(timing_cmap))
        else:
            msg = f"{colors} is not a valid loman colors parameter for visualization"
            raise ValueError(msg)

        node_formatters.append(StandardStylingOverrides())
        node_formatters.append(RectBlocks())

        return CompositeNodeFormatter(node_formatters)


def aggregate_states(states: Sequence[States | None]) -> States | None:
    """Reduce the states of one rendered node's members to a single state.

    A rendered node stands for either one computation node or, when a block is
    collapsed, all of its members. A single member reports its own state.
    Otherwise ERROR wins, then STALE, then the common state if every member
    agrees, and a genuine mixture reduces to ``None``.

    ``None`` is Loman's mixed marker throughout: :class:`ColorByState` paints it
    white and the notebook widget labels it ``MIXED``. Both read it from here so
    that the rendered colour and the reported state cannot drift apart.

    :param states: States of the members behind one rendered node.
    :return: The state to display, or ``None`` when the members disagree.
    """
    if len(states) == 1:
        return states[0]
    if any(s == States.ERROR for s in states):
        return States.ERROR
    if any(s == States.STALE for s in states):
        return States.STALE
    first = states[0] if states else None
    return first if all(s == first for s in states) else None


class ColorByState(NodeFormatter):
    """Node formatter that colors nodes based on their computation state."""

    DEFAULT_STATE_COLORS: ClassVar[dict[States | None, str]] = {
        None: "#ffffff",  # xkcd white
        States.PLACEHOLDER: "#f97306",  # xkcd orange
        States.UNINITIALIZED: "#0343df",  # xkcd blue
        States.STALE: "#ffff14",  # xkcd yellow
        States.COMPUTABLE: "#9dff00",  # xkcd bright yellow green
        States.UPTODATE: "#15b01a",  # xkcd green
        States.ERROR: "#e50000",  # xkcd red
        States.PINNED: "#bf77f6",  # xkcd light purple
    }

    def __init__(self, state_colors: dict[States | None, str] | None = None) -> None:
        """Initialize with custom state color mapping."""
        if state_colors is None:
            state_colors = self.DEFAULT_STATE_COLORS.copy()
        self.state_colors = state_colors

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format node color based on computation state."""
        state = aggregate_states([node.data.get(NodeAttributes.STATE, None) for node in nodes])
        return {"style": "filled", "fillcolor": self.state_colors[state]}


def _timing_color(value: float) -> tuple[float, float, float, float]:
    """Sample the original 256-step green, yellow and red timing gradient."""
    if np.isnan(value):
        return (0.0, 0.0, 0.0, 0.0)
    # Map each bin to its position between the first and last samples.
    position = int(min(max(value, 0.0) * 256, 255)) / 255
    green, yellow, red = (21, 176, 26), (255, 255, 20), (229, 0, 0)
    if position < 0.5:
        start, end, weight = green, yellow, 2 * position
    else:
        start, end, weight = yellow, red, 2 * position - 1
    r, g, b = ((a + (b - a) * weight) / 255 for a, b in zip(start, end, strict=True))
    return r, g, b, 1.0


class ColorByTiming(NodeFormatter):
    """Node formatter that colors nodes based on their execution timing."""

    def __init__(self, cmap: Colormap | None = None) -> None:
        """Initialize with an optional colormap for timing visualization."""
        self.cmap = _timing_color if cmap is None else cmap
        self.min_duration: float = float("nan")
        self.max_duration: float = float("nan")

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate the color mapping based on node timing data."""
        durations: list[float] = []
        for node in nodes:
            timing = node.data.get(NodeAttributes.TIMING)
            if timing is not None:
                durations.append(timing.duration)
        if durations:
            self.max_duration = max(durations)
            self.min_duration = min(durations)

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format a node with timing-based coloring."""
        if len(nodes) == 1:
            data = nodes[0].data
            timing_data = data.get(NodeAttributes.TIMING)
            if timing_data is None:
                col = "#FFFFFF"
            else:
                duration = timing_data.duration
                norm_duration: float = (duration - self.min_duration) / max(1e-8, self.max_duration - self.min_duration)
                rgb = self.cmap(norm_duration)[:3]
                col = "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)
            return {"style": "filled", "fillcolor": col}
        return None


class ShapeByType(NodeFormatter):
    """Node formatter that sets node shapes based on their type."""

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format a node with type-based shape styling."""
        if len(nodes) == 1:
            data = nodes[0].data
            value = data.get(NodeAttributes.VALUE)
            if value is None:
                return None
            if isinstance(value, np.ndarray):
                return {"shape": "rect"}
            elif isinstance(value, pd.DataFrame):
                return {"shape": "box3d"}
            elif np.isscalar(value):
                return {"shape": "ellipse"}
            elif isinstance(value, (list, tuple)):
                return {"shape": "ellipse", "peripheries": 2}
            elif isinstance(value, dict):
                return {"shape": "house", "peripheries": 2}
            elif isinstance(value, _ComputationLike):
                return {"shape": "hexagon"}
            else:
                return {"shape": "diamond"}
        return None


class RectBlocks(NodeFormatter):
    """Node formatter that shapes composite nodes as rectangles."""

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Return rectangle shape for composite nodes."""
        if is_composite:
            return {"shape": "rect", "peripheries": 2}
        return None


class StandardLabel(NodeFormatter):
    """Node formatter that sets node labels."""

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Return standard label for node."""
        return {"label": name.label}


def get_group_path(name: NodeKey, data: dict[str, Any]) -> NodeKey:
    """Determine the group path for a node based on name hierarchy and group attribute."""
    name_group_path = name.parent
    attribute_group = data.get(NodeAttributes.GROUP)
    attribute_group_path = None if attribute_group is None else NodeKey((attribute_group,))

    group_path = name_group_path.join(attribute_group_path)
    return group_path


class StandardGroup(NodeFormatter):
    """Node formatter that applies standard grouping styles."""

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format a node with standard group styling."""
        if len(nodes) == 1:
            data = nodes[0].data
            group_path = get_group_path(name, data)
        else:
            group_path = name.parent
        if group_path.is_root:
            return None
        return {"_group": group_path}


class StandardStylingOverrides(NodeFormatter):
    """Node formatter that applies standard styling overrides."""

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate formatter based on all nodes in the graph."""

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format a node with standard styling overrides."""
        if len(nodes) == 1:
            data = nodes[0].data
            style = data.get(NodeAttributes.STYLE)
            if style is None:
                return None
            if style == "small":
                return {"width": 0.3, "height": 0.2, "fontsize": 8}
            elif style == "dot":
                return {"shape": "point", "width": 0.1, "peripheries": 1}
        return None


@dataclass
class CompositeNodeFormatter(NodeFormatter):
    """A node formatter that combines multiple formatters together."""

    formatters: list[NodeFormatter] = field(default_factory=list)

    def calibrate(self, nodes: list[Node]) -> None:
        """Calibrate all the contained formatters with the given nodes."""
        for formatter in self.formatters:
            formatter.calibrate(nodes)

    def format(self, name: NodeKey, nodes: list[Node], is_composite: bool) -> dict[str, Any] | None:
        """Format a node by combining output from all contained formatters."""
        d: dict[str, Any] = {}
        for formatter in self.formatters:
            format_attrs = formatter.format(name, nodes, is_composite)
            if format_attrs is not None:
                d.update(format_attrs)
        return d


@dataclass
class GraphView:
    """A view for visualizing computation graphs as graphical diagrams."""

    computation: "Computation"
    root: Name | None = None
    node_formatter: NodeFormatter | None = None
    node_transformations: dict[Name, str] | None = None
    collapse_all: bool = True

    graph_attr: dict[str, Any] | None = None
    node_attr: dict[str, Any] | None = None
    edge_attr: dict[str, Any] | None = None

    struct_dag: nx.DiGraph | None = None
    viz_dag: nx.DiGraph | None = None
    viz_dot: pydotplus.Dot | None = None
    original_nodes: defaultdict[NodeKey, list[NodeKey]] = field(default_factory=lambda: defaultdict(list), init=False)
    composite_nodes: set[NodeKey] = field(default_factory=set, init=False)
    node_index_map: dict[NodeKey, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        """Initialize the graph view after dataclass construction."""
        self.refresh()

    @staticmethod
    def get_sub_block(
        dag: nx.DiGraph, root: Name | None, node_transformations: dict[NodeKey, str]
    ) -> tuple[nx.DiGraph, defaultdict[NodeKey, list[NodeKey]], set[NodeKey]]:
        """Extract a subgraph with node transformations for visualization."""
        d_transform_to_nodes: defaultdict[str, list[NodeKey]] = defaultdict(list)
        for nk, transform in node_transformations.items():
            d_transform_to_nodes[transform].append(nk)

        dag_out: nx.DiGraph = nx.DiGraph()

        d_original_to_mapped: dict[NodeKey, NodeKey] = {}
        s_collapsed: set[NodeKey] = set()

        for nk_original in dag.nodes():
            nk_mapped = nk_original.drop_root(root)
            if nk_mapped is None:
                continue
            nk_highest_collapse = nk_original
            is_collapsed = False
            for nk_collapse in d_transform_to_nodes[NodeTransformations.COLLAPSE]:
                if nk_highest_collapse.is_descendent_of(nk_collapse):
                    nk_highest_collapse = nk_collapse
                    is_collapsed = True
            nk_mapped = nk_highest_collapse.drop_root(root)
            if nk_mapped is None:  # pragma: no cover
                continue
            d_original_to_mapped[nk_original] = nk_mapped
            if is_collapsed:
                s_collapsed.add(nk_mapped)

        for nk_mapped in d_original_to_mapped.values():
            dag_out.add_node(nk_mapped)

        for nk_u, nk_v in dag.edges():
            nk_mapped_u = d_original_to_mapped.get(nk_u)
            nk_mapped_v = d_original_to_mapped.get(nk_v)
            if nk_mapped_u is None or nk_mapped_v is None or nk_mapped_u == nk_mapped_v:
                continue
            dag_out.add_edge(nk_mapped_u, nk_mapped_v)

        for nk in d_transform_to_nodes[NodeTransformations.CONTRACT]:
            contract_node(dag_out, d_original_to_mapped[nk])
            del d_original_to_mapped[nk]

        d_mapped_to_original: defaultdict[NodeKey, list[NodeKey]] = defaultdict(list)
        for nk_original, nk_mapped in d_original_to_mapped.items():
            if nk_mapped in dag_out.nodes:
                d_mapped_to_original[nk_mapped].append(nk_original)

        s_collapsed.intersection_update(dag_out.nodes)

        return dag_out, d_mapped_to_original, s_collapsed

    def _initialize_transforms(self) -> dict[NodeKey, str]:
        """Initialize node transformations for visualization."""
        node_transformations: dict[NodeKey, str] = {}
        if self.collapse_all:
            self._apply_default_collapse_transforms(node_transformations)
        self._apply_custom_transforms(node_transformations)
        return node_transformations

    def _apply_default_collapse_transforms(self, node_transformations: dict[NodeKey, str]) -> None:
        """Apply default collapse transformations to tree nodes."""
        for n in self.computation.get_tree_descendents(self.root):
            nk = to_nodekey(n)
            if not self.computation.has_node(nk):
                node_transformations[nk] = NodeTransformations.COLLAPSE

    def _apply_custom_transforms(self, node_transformations: dict[NodeKey, str]) -> dict[NodeKey, str]:
        """Apply user-specified custom transformations to nodes."""
        if self.node_transformations is not None:
            for rule_name, transform in self.node_transformations.items():
                include_ancestors = transform == NodeTransformations.EXPAND
                rule_nk = to_nodekey(rule_name)
                if is_pattern(rule_nk):
                    apply_nodes: set[NodeKey] = set()
                    for n in self.computation.get_tree_descendents(self.root):
                        nk = to_nodekey(n)
                        if match_pattern(rule_nk, nk):
                            apply_nodes.add(nk)
                else:
                    apply_nodes = {rule_nk}
                    node_transformations[rule_nk] = transform
                if include_ancestors:
                    for nk in apply_nodes:
                        for nk1 in nk.ancestors():
                            if nk1.is_root or nk1 == self.root:
                                break
                            node_transformations[nk1] = NodeTransformations.EXPAND
                for r_nk in apply_nodes:
                    node_transformations[r_nk] = transform
        return node_transformations

    def _create_visualization_dag(
        self,
        original_nodes: defaultdict[NodeKey, list[NodeKey]],
        composite_nodes: set[NodeKey],
        node_index_map: dict[NodeKey, str],
    ) -> nx.DiGraph:
        """Create the visualization DAG from structure and node data."""
        node_formatter = self.node_formatter
        if node_formatter is None:
            node_formatter = NodeFormatter.create()
        assert self.struct_dag is not None  # noqa: S101
        return create_viz_dag(
            self.struct_dag,
            self.computation.dag,
            node_formatter,
            original_nodes,
            composite_nodes,
            node_index_map=node_index_map,
        )

    def _create_dot_graph(self) -> pydotplus.Dot:
        """Create a PyDot graph from the visualization DAG."""
        return to_pydot(self.viz_dag, self.graph_attr, self.node_attr, self.edge_attr)

    def refresh(self) -> None:
        """Refresh the visualization by rebuilding the graph structure."""
        node_transformations = self._initialize_transforms()
        self.struct_dag, self.original_nodes, self.composite_nodes = self.get_sub_block(
            self.computation.dag, self.root, node_transformations
        )
        self.node_index_map = {}
        self.viz_dag = self._create_visualization_dag(self.original_nodes, self.composite_nodes, self.node_index_map)
        self.viz_dot = self._create_dot_graph()

    def svg(self) -> str | None:
        """Generate SVG representation of the visualization."""
        if self.viz_dot is None:
            return None
        svg_bytes: bytes = self.viz_dot.create_svg()  # type: ignore[attr-defined]
        return svg_bytes.decode("utf-8")

    def view(self) -> None:  # pragma: no cover
        """Open the visualization in a PDF viewer."""
        assert self.viz_dot is not None  # noqa: S101
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(self.viz_dot.create_pdf())  # type: ignore[attr-defined]
            if sys.platform == "win32":
                os.startfile(f.name)  # pragma: no cover  # nosec B606  # noqa: S606
            else:
                subprocess.run(["open", f.name], check=False)  # pragma: no cover  # nosec B603 B607  # noqa: S603, S607

    def _repr_svg_(self) -> str | None:
        """Return SVG representation for Jupyter notebook display."""
        return self.svg()


def create_viz_dag(
    struct_dag: nx.DiGraph,
    comp_dag: nx.DiGraph,
    node_formatter: NodeFormatter,
    original_nodes: defaultdict[NodeKey, list[NodeKey]],
    composite_nodes: set[NodeKey],
    node_index_map: dict[NodeKey, str] | None = None,
) -> nx.DiGraph:
    """Create a visualization DAG from the computation structure.

    :param struct_dag: Structural graph of the nodes actually being rendered.
    :param comp_dag: The full computation graph, for node data.
    :param node_formatter: Formatter supplying each node's Graphviz attributes.
    :param original_nodes: Members standing behind each rendered node.
    :param composite_nodes: Rendered nodes that stand for a collapsed block.
    :param node_index_map: Optional dict to fill in with the node-key to
        rendered-name mapping. The mapping is assigned by enumeration order and
        cannot be reconstructed afterwards, so callers that need node identity
        --- the notebook widget, via :attr:`GraphView.node_index_map` --- pass a
        dict in rather than duplicating the numbering rule.
    :return: The visualization DAG, ready to convert to Graphviz.
    """
    if node_formatter is not None:
        nodes: list[Node] = []
        for nodekey in struct_dag.nodes:
            for original_nodekey in original_nodes[nodekey]:
                data = comp_dag.nodes[original_nodekey]
                n = Node(nodekey, original_nodekey, data)
                nodes.append(n)
        node_formatter.calibrate(nodes)

    viz_dag: nx.DiGraph = nx.DiGraph()
    if node_index_map is None:
        node_index_map = {}
    for i, nodekey in enumerate(struct_dag.nodes):
        short_name = f"n{i}"
        attr_dict: dict[str, Any] | None = None

        if node_formatter is not None:
            nodes = []
            for original_nodekey in original_nodes[nodekey]:
                data = comp_dag.nodes[original_nodekey]
                n = Node(nodekey, original_nodekey, data)
                nodes.append(n)
            is_composite = nodekey in composite_nodes
            attr_dict = node_formatter.format(nodekey, nodes, is_composite)
        if attr_dict is None:  # pragma: no cover
            attr_dict = {}

        attr_dict = {k: v for k, v in attr_dict.items() if v is not None}

        viz_dag.add_node(short_name, **attr_dict)
        node_index_map[nodekey] = short_name

    for name1, name2 in struct_dag.edges():
        short_name_1 = node_index_map[name1]
        short_name_2 = node_index_map[name2]

        group_path1 = get_group_path(name1, struct_dag.nodes[name1])
        group_path2 = get_group_path(name2, struct_dag.nodes[name2])
        group_path = NodeKey.common_parent(group_path1, group_path2)

        edge_attr_dict: dict[str, Any] = {}
        if not group_path.is_root:
            # group_path = None
            edge_attr_dict["_group"] = group_path

        viz_dag.add_edge(short_name_1, short_name_2, **edge_attr_dict)

    return viz_dag


def _group_nodes_and_edges(
    viz_dag: nx.DiGraph,
) -> tuple[NodeKey, dict[NodeKey, list[str]], dict[NodeKey, list[tuple[str, str]]]]:
    """Group nodes and edges by their groups."""
    root = NodeKey.root()

    node_groups: dict[NodeKey, list[str]] = {}
    for name, data in viz_dag.nodes(data=True):
        group = data.get("_group", root)
        node_groups.setdefault(group, []).append(name)

    edge_groups: dict[NodeKey, list[tuple[str, str]]] = {}
    for name1, name2, data in viz_dag.edges(data=True):
        group = data.get("_group", root)
        edge_groups.setdefault(group, []).append((name1, name2))

    return root, node_groups, edge_groups


def _create_pydot_nodes(
    viz_dag: nx.DiGraph,
    node_groups: dict[NodeKey, list[str]],
    subgraphs: dict[NodeKey, pydotplus.Dot | pydotplus.Subgraph],
    root: NodeKey,
) -> None:
    """Create PyDot nodes for each group."""
    for group, names in node_groups.items():
        c = subgraphs[root] if group is root else create_subgraph(group)

        for name in names:
            node = pydotplus.Node(name)
            for k, v in viz_dag.nodes[name].items():
                if not k.startswith("_"):
                    node.set(k, v)
            c.add_node(node)

        subgraphs[group] = c


def _ensure_parent_subgraphs(subgraphs: dict[NodeKey, pydotplus.Dot | pydotplus.Subgraph]) -> None:
    """Ensure all parent subgraphs exist in the hierarchy."""
    groups = list(subgraphs.keys())
    for group in groups:
        group1 = group
        while True:
            if group1.is_root:
                break
            group1 = group1.parent
            if group1 in subgraphs:
                break
            subgraphs[group1] = create_subgraph(group1)


def _link_subgraphs(subgraphs: dict[NodeKey, pydotplus.Dot | pydotplus.Subgraph]) -> None:
    """Link subgraphs to their parents."""
    for group, subgraph in subgraphs.items():
        if group.is_root:
            continue
        parent = group
        while True:
            parent = parent.parent
            if parent in subgraphs or parent.is_root:
                break
        subgraphs[parent].add_subgraph(subgraph)


def _add_edges_to_subgraphs(
    edge_groups: dict[NodeKey, list[tuple[str, str]]], subgraphs: dict[NodeKey, pydotplus.Dot | pydotplus.Subgraph]
) -> None:
    """Add edges to their respective subgraphs."""
    for group, edges in edge_groups.items():
        c = subgraphs[group]
        for name1, name2 in edges:
            edge = pydotplus.Edge(name1, name2)
            c.add_edge(edge)


def to_pydot(
    viz_dag: nx.DiGraph | None,
    graph_attr: dict[str, Any] | None = None,
    node_attr: dict[str, Any] | None = None,
    edge_attr: dict[str, Any] | None = None,
) -> pydotplus.Dot:
    """Convert a visualization DAG to a PyDot graph for rendering."""
    assert viz_dag is not None  # noqa: S101
    root, node_groups, edge_groups = _group_nodes_and_edges(viz_dag)

    subgraphs: dict[NodeKey, pydotplus.Dot | pydotplus.Subgraph] = {
        root: create_root_graph(graph_attr, node_attr, edge_attr)
    }

    _create_pydot_nodes(viz_dag, node_groups, subgraphs, root)
    _ensure_parent_subgraphs(subgraphs)
    _link_subgraphs(subgraphs)
    _add_edges_to_subgraphs(edge_groups, subgraphs)

    result = subgraphs[root]
    assert isinstance(result, pydotplus.Dot)  # noqa: S101
    return result


def create_root_graph(
    graph_attr: dict[str, Any] | None, node_attr: dict[str, Any] | None, edge_attr: dict[str, Any] | None
) -> pydotplus.Dot:
    """Create root Graphviz graph with specified attributes.

    Notes:
        Graphviz attributes like size expect a quoted string when containing
        commas (e.g. "10,8"). Some pydotplus setters don't auto-quote, which
        can produce a DOT syntax error near ',' if we pass a raw string.
        We defensively quote string values that contain commas or whitespace.
    """

    def _normalize_attr_value(v: Any) -> Any:
        """Normalize attribute values for Graphviz, quoting strings as needed."""
        # Keep numeric values as-is
        if isinstance(v, (int, float)):
            return v
        s = str(v)
        # If already quoted, keep
        if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
            return s
        # Quote if contains comma, whitespace, or special characters
        if any(c in s for c in [",", " ", "\t", "\n"]) or s == "":
            return f'"{s}"'
        return s

    root_graph = pydotplus.Dot()
    if graph_attr is not None:
        for k, v in graph_attr.items():
            root_graph.set(k, _normalize_attr_value(v))
    if node_attr is not None:
        # For node/edge defaults, normalize each value too
        node_defaults = {k: _normalize_attr_value(v) for k, v in node_attr.items()}
        root_graph.set_node_defaults(**node_defaults)
    if edge_attr is not None:
        edge_defaults = {k: _normalize_attr_value(v) for k, v in edge_attr.items()}
        root_graph.set_edge_defaults(**edge_defaults)
    return root_graph


def create_subgraph(group: NodeKey) -> pydotplus.Subgraph:
    """Create a Graphviz subgraph for a node group."""
    c = pydotplus.Subgraph("cluster_" + str(group))
    c.obj_dict["attributes"]["label"] = str(group)
    return c
