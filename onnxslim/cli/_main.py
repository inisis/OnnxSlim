from __future__ import annotations

import onnx

from onnxslim.argparser import OnnxSlimKwargs


def _graph_state(model: onnx.ModelProto) -> tuple:
    """Keep references to the previous pass without importing another GraphSurgeon graph.

    The exporter replaces graph fields and only retains unchanged initializers.
    Tuples detach the repeated containers, so comparison skips identical weights.
    """
    graph = model.graph
    return (
        tuple(graph.node),
        tuple(graph.input),
        tuple(graph.output),
        tuple(graph.value_info),
        tuple(graph.initializer),
        tuple(graph.sparse_initializer),
        tuple(model.opset_import),
        tuple(model.functions),
    )


def slim(model: str | onnx.ModelProto | list[str | onnx.ModelProto], *args, **kwargs: OnnxSlimKwargs):
    from pathlib import Path

    from onnxslim.external_data import implicit_locations, source_dir

    directory = str(Path(model).absolute().parent) if isinstance(model, str) else None
    token = source_dir.set(directory)
    locations_token = implicit_locations.set(set())
    try:
        return _slim(model, *args, **kwargs)
    finally:
        implicit_locations.reset(locations_token)
        source_dir.reset(token)


def _slim(model, *args, **kwargs):
    import os
    import time
    from pathlib import Path

    from onnxslim.core import (
        OptimizationSettings,
        convert_data_format,
        freeze,
        input_modification,
        input_shape_modification,
        optimize,
        output_modification,
        shape_infer,
    )
    from onnxslim.external_data import load_model, materialize_model
    from onnxslim.third_party.onnx_graphsurgeon.importers.onnx_importer import get_onnx_tensor_shape
    from onnxslim.utils import (
        check_onnx,
        check_result,
        dump_model_info_to_disk,
        init_logging,
        onnxruntime_inference,
        print_model_info_as_table,
        save,
        summarize_model,
        update_outputs_dims,
    )

    output_model = args[0] if len(args) > 0 else kwargs.get("output_model", None)
    model_check = kwargs.get("model_check", False)
    input_shapes = kwargs.get("input_shapes", None)
    inputs = kwargs.get("inputs", None)
    outputs = kwargs.get("outputs", None)
    no_shape_infer = kwargs.get("no_shape_infer", False)
    skip_optimizations = kwargs.get("skip_optimizations", None)
    dtype = kwargs.get("dtype", None)
    skip_fusion_patterns = kwargs.get("skip_fusion_patterns", None)
    size_threshold = kwargs.get("size_threshold", None)
    size_threshold = int(size_threshold) if size_threshold else None
    kwargs.get("inspect", False)
    dump_to_disk = kwargs.get("dump_to_disk", False)
    save_as_external_data = kwargs.get("save_as_external_data", False)
    model_check_inputs = kwargs.get("model_check_inputs", None)
    verbose = kwargs.get("verbose", False)

    logger = init_logging(verbose)

    MAX_ITER = int(os.getenv("ONNXSLIM_MAX_ITER")) if os.getenv("ONNXSLIM_MAX_ITER") else 10

    start_time = time.time()

    def get_info(model, inspect=False):
        if isinstance(model, str):
            model_name = Path(model).name
            if inspect:
                from onnxslim.embedded import load_graph

                model = load_graph(model, set())
            elif model_check or dtype or os.getenv("ONNXSLIM_DEBUG"):
                model = onnx.load(model)
            else:
                defer_constants = MAX_ITER > 0 and "constant_folding" not in (skip_optimizations or ())
                model = load_model(model, defer_constants=defer_constants)
        else:
            model_name = "OnnxModel"

        freeze(model)

        if not inspect:
            return model_name, model

        model_info = summarize_model(model, model_name)

        return model_info

    owns_model = isinstance(model, str)
    if isinstance(model, list):
        model_info_list = [get_info(m, inspect=True) for m in model]

        if dump_to_disk:
            [dump_model_info_to_disk(info) for info in model_info_list]

        print_model_info_as_table(model_info_list)

        return
    else:
        model_name, model = get_info(model)
        if output_model:
            original_info = summarize_model(model, model_name)

    if inputs:
        model = input_modification(model, inputs)

    if input_shapes:
        model = input_shape_modification(model, input_shapes)

    if outputs:
        model = output_modification(model, outputs)

    if model_check:
        input_data_dict, raw_onnx_output, model = check_onnx(model, model_check_inputs)

    # Preserve unnamed dimensions as None, not TensorInfo's display placeholder "?".
    output_info = {o.name: get_onnx_tensor_shape(o) for o in model.graph.output}

    OptimizationSettings.reset(skip_optimizations)
    if OptimizationSettings.enabled():
        graph_check_point = _graph_state(model)
        while MAX_ITER > 0:
            logger.debug(f"iter: {MAX_ITER}")
            # Only reuse protobuf storage loaded here or returned by a previous pass.
            model = optimize(model, skip_fusion_patterns, size_threshold, reuse_model=owns_model)
            owns_model = True
            if not no_shape_infer:
                model = shape_infer(model)
            graph = _graph_state(model)
            if graph == graph_check_point:
                logger.debug(f"converged at iter: {MAX_ITER}")
                break
            else:
                graph_check_point = graph

            MAX_ITER -= 1

    if not no_shape_infer and not OptimizationSettings.enabled():
        model = shape_infer(model)

    if dtype:
        model = convert_data_format(model, dtype)

    model = update_outputs_dims(model, output_dims=output_info)

    if model_check:
        slimmed_onnx_output, model = onnxruntime_inference(model, input_data_dict)
        if not check_result(raw_onnx_output, slimmed_onnx_output):
            return None

    if not output_model:
        return materialize_model(model)

    slimmed_info = summarize_model(model, output_model)
    save(model, output_model, model_check, save_as_external_data, slimmed_info)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print_model_info_as_table(
        [original_info, slimmed_info],
        elapsed_time,
    )


def main():
    """Entry point for the OnnxSlim toolkit, processes command-line arguments and passes them to the slim function."""
    from onnxslim.argparser import (
        CheckerArguments,
        ModelArguments,
        ModificationArguments,
        OnnxSlimArgumentParser,
        OptimizationArguments,
    )

    argument_parser = OnnxSlimArgumentParser(
        ModelArguments, OptimizationArguments, ModificationArguments, CheckerArguments
    )
    model_args, optimization_args, modification_args, checker_args = argument_parser.parse_args_into_dataclasses()

    if not checker_args.inspect and checker_args.dump_to_disk:
        argument_parser.error("dump_to_disk can only be used with --inspect")

    if not optimization_args.no_shape_infer:
        from onnxslim.utils import check_onnx_compatibility, is_onnxruntime_available

        if is_onnxruntime_available():
            check_onnx_compatibility()

    slim(
        model_args.input_model,
        model_args.output_model,
        **optimization_args.__dict__,
        **modification_args.__dict__,
        **checker_args.__dict__,
    )

    return 0
