"""Read back a saved DyG event index without loading any model."""

import json
import math
from pathlib import Path

import networkx as nx


GRAPH = "graph_event_dynamic_graph.graphml"


def check_graph(index: Path, expected_nodes: int, expected_edges: int | None = None,
                *, source_graph: nx.Graph | None = None) -> dict:
    graph = nx.read_graphml(index / GRAPH)
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    if graph.is_directed() or graph.is_multigraph() or not n or n != expected_nodes:
        raise ValueError(f"Expected a simple undirected graph of {expected_nodes} nodes, got {graph}")
    if not m or (expected_edges is not None and m != expected_edges):
        raise ValueError(f"Saved graph has {m} edges, expected {expected_edges or 'nonzero'}")
    if source_graph is not None and dict(graph.nodes(data=True)) != dict(source_graph.nodes(data=True)):
        raise ValueError("Event IDs or node attributes changed during relationship repair")
    for u, v, edge in graph.edges(data=True):
        weight = edge.get("weight", 0)
        if (u == v or edge.get("relation_type") != "event_temporal_proximity"
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f"Invalid event relationship: {u} -- {v}")
    vectors = json.loads((index / "vdb_events.json").read_text(encoding="utf-8"))["data"]
    if (len(vectors) != n or {row["__id__"] for row in vectors} != set(graph)
            or any(row["__id__"] != row["event_id"] for row in vectors)):
        raise ValueError("Event vector IDs do not match graph nodes")
    sizes = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    isolated = sizes.count(1)
    return {
        "nodes": n, "edges": m, "vectors": len(vectors), "isolates": isolated,
        "nodes_with_neighbors": n - isolated, "connected_components": len(sizes),
        "nontrivial_components": len(sizes) - isolated, "is_connected": len(sizes) == 1,
        "largest_component": sizes[0], "largest_component_fraction": sizes[0] / n,
        "average_degree": 2 * m / n,
    }
