from __future__ import annotations

import logging
from collections import Counter
from typing import List, Optional, Union

import onnx

import onnxslim.third_party.onnx_graphsurgeon as gs
from onnxslim.core.pattern.registry import get_fusion_patterns
from onnxslim.third_party.onnx_graphsurgeon.ir.graph import Graph

logger = logging.getLogger("onnxslim")

from .dead_node_elimination import dead_node_elimination
from .runtime_dependent_shapes import forget_runtime_dependent_shapes
from .subexpression_elimination import subexpression_elimination
from .weight_tying import tie_weights


class OptimizationSettings:
    constant_folding = True
    graph_fusion = True
    dead_node_elimination = True
    subexpression_elimination = True
    weight_tying = True

    @classmethod
    def keys(cls):
        return [
            "constant_folding",
            "graph_fusion",
            "dead_node_elimination",
            "subexpression_elimination",
            "weight_tying",
        ]

    @classmethod
    def reset(cls, skip_optimizations: list[str] | None = None):
        for key in cls.keys():
            if skip_optimizations and key in skip_optimizations:
                setattr(cls, key, False)
            else:
                setattr(cls, key, True)

    @classmethod
    def stats(cls):
        return {key: getattr(cls, key) for key in cls.keys()}

    @classmethod
    def enabled(cls):
        return any([getattr(cls, key) for key in cls.keys()])


def optimize_model(
    model: onnx.ModelProto | gs.Graph,
    skip_fusion_patterns: str | None = None,
    *,
    reuse_model: onnx.ModelProto | None = None,
) -> onnx.ModelProto:
    """Optimize and transform the given ONNX model using various fusion patterns and graph rewriting techniques."""
    graph = model if isinstance(model, gs.Graph) else gs.import_onnx(model)
    if OptimizationSettings.graph_fusion:
        logger.debug("Start graph_fusion.")
        fusion_patterns = get_fusion_patterns(skip_fusion_patterns)
        graph_fusion(graph, fusion_patterns)
        logger.debug("Finish graph_fusion.")
    if OptimizationSettings.dead_node_elimination:
        logger.debug("Start dead_node_elimination.")
        dead_node_elimination(graph)
        graph.cleanup(remove_unused_graph_inputs=True).toposort()
        logger.debug("Finish dead_node_elimination.")
    if OptimizationSettings.subexpression_elimination:
        logger.debug("Start subexpression_elimination.")
        subexpression_elimination(graph)
        graph.cleanup(remove_unused_graph_inputs=True).toposort()
        logger.debug("Finish subexpression_elimination.")
    if OptimizationSettings.weight_tying:
        logger.debug("Start weight_tying.")
        tie_weights(graph)
        logger.debug("Finish weight_tying.")
    model = gs.export_onnx(graph, reuse_model=reuse_model)

    return model


@gs.Graph.register()
def replace_custom_layer(
    self,
    op: str,
    inputs,
    outputs: list[str],
    name: str,
    attrs: dict | None = None,
    domain: str = "ai.onnx.contrib",
):
    """Replace a custom layer in the computational graph with specified parameters and domain."""
    return self.layer(
        op=op,
        inputs=inputs,
        outputs=outputs,
        name=name,
        attrs=attrs,
        domain=domain,
    )


def get_tensor_names(graph: Graph):
    """Collect the names of all tensors in a graph and its nested subgraphs."""
    names = set(graph.tensors()) | {tensor.name for tensor in graph.outputs}
    for subgraph in graph.subgraphs():
        names |= get_tensor_names(subgraph)
    return names


def graph_fusion(graph: Graph, fusion_patterns: dict, is_subgraph=False, used_names: set | None = None):
    if used_names is None:
        used_names = get_tensor_names(graph)
    for subgraph in graph.subgraphs():
        graph_fusion(subgraph, fusion_patterns, is_subgraph=True, used_names=used_names)

    fusion_pairs = find_matches(graph, fusion_patterns, used_names)
    for match in fusion_pairs.values():
        graph.replace_custom_layer(**match)

    graph.cleanup(remove_unused_graph_inputs=True if not is_subgraph else False).toposort()


def find_matches(graph: Graph, fusion_patterns: dict, used_names: set | None = None):
    """Find matching patterns in the graph based on provided fusion patterns."""
    match_map = {}
    if used_names is None:
        used_names = get_tensor_names(graph)
    # Tensors that a rewrite must not detach from their producer: the graph outputs and the inputs of the
    # replacement nodes found so far, which are only added to the graph once every match is collected.
    observed_ids = {id(output) for output in graph.outputs}
    node_ids = {id(node) for node in graph.nodes}

    counter = Counter()
    for node in reversed(graph.nodes):
        if node.outputs and node.outputs[0].name not in match_map:
            for layer_type, matchers in fusion_patterns.items():
                for pattern_matcher in matchers:
                    if not pattern_matcher.applies_to(graph.opset):
                        continue
                    match = pattern_matcher.match(node)
                    if match:
                        if pattern_matcher.has_intermediate_graph_output(observed_ids):
                            logger.debug(
                                f"skipping pattern {layer_type}: an intermediate tensor is used elsewhere"
                            )
                            continue
                        pattern_matcher.used_names = used_names
                        pattern_matcher.node_ids = node_ids
                        match_case = pattern_matcher.rewrite(opset=graph.opset)
                        logger.debug(f"matched pattern {layer_type}")
                        for _, match in match_case.items():
                            if "op" not in match:
                                match.update({"op": layer_type})
                            if "name" not in match:
                                match.update({"name": f"{layer_type.lower()}_{counter[layer_type]}"})
                            counter.update([layer_type])
                            observed_ids.update(id(tensor) for tensor in match["inputs"])
                            used_names.update(tensor.name for tensor in match["inputs"] if hasattr(tensor, "name"))
                        match_map.update(match_case)
                        break

    return match_map


def get_previous_node_by_type(node, op_type, trajectory=None):
    """Recursively find and return the first preceding node of a specified type in the computation graph."""
    if trajectory is None:
        trajectory = []
    node_feeds = node.feeds
    for node_feed in node_feeds:
        trajectory.append(node_feed)
        if node_feed.op == op_type:
            return trajectory
        else:
            return get_previous_node_by_type(node_feed, op_type, trajectory)
