import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import pytest
import timm
import torch
import torchvision.models as models

PRETRAINED = False

os.makedirs("tmp", exist_ok=True)


class TestTorchVisionClass:
    @pytest.mark.parametrize(
        "model",
        (
            models.resnet18,
            models.alexnet,
            models.squeezenet1_0,
            models.googlenet,
        ),
    )
    def test_torchvision(self, request, model, shape=(1, 3, 224, 224)):
        """Test various TorchVision models with random input tensors of a specified shape."""
        model = model(pretrained=PRETRAINED)
        x = torch.rand(shape)
        directory = f"tmp/{request.node.name}"
        os.makedirs(directory, exist_ok=True)

        filename = f"{directory}/{request.node.name}.onnx"
        slim_filename = f"{directory}/{request.node.name}_slim.onnx"

        torch.onnx.export(model, x, filename, opset_version=14, dynamo=False)

        command = f"onnxslim {filename} {slim_filename}"
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        output = result.stderr.strip()
        # Assert the expected return code
        print(output)
        assert result.returncode == 0

        shutil.rmtree(directory, ignore_errors=True)


def timm_case(name):
    # Size hints only control concurrency. Every registered model gets one test.
    if re.search(r"giant|gigantic|enormous|_[1-9]\d*b_|regnety_2560", name):
        return pytest.param(name, marks=pytest.mark.timm_giant)
    # These exports exhausted a 62 GiB runner when paired with another model.
    if name in (
        "resnetv2_152x4_bit",
        "mvitv2_huge_cls",
        "vit_so400m_patch14_siglip_gap_896",
    ):
        return pytest.param(name, marks=pytest.mark.timm_serial)
    if re.search(
        r"huge|xlarge|nfnet_f|resnetv2_.*x[23]|mvitv2_large|mobilenetv5_300m|volo_d[45]",
        name,
    ):
        return pytest.param(name, marks=pytest.mark.timm_heavy)
    if re.search(
        r"large|_xl|_l2|efficientvit_l3|coatnet_[45]|cait_m|[3-9]\d\dm(_|$)"
        r"|mixer_l|regnety_(640|1280)|resnet50x64|resnext101_32x(16|32)"
        r"|resnetrs420|vit_base_patch16_18x2",
        name,
    ):
        return pytest.param(name, marks=pytest.mark.timm_large)
    return name


class TestTimmClass:
    @pytest.mark.parametrize(
        "model_name", [timm_case(name) for name in timm.list_models()]
    )
    def test_timm(self, model_name):
        # Keep fused attention for the 4096-token ViT to avoid tracing dense
        # attention matrices for every layer. PyTorch exports SDPA at opset 14.
        exportable = model_name != "vit_so400m_patch14_siglip_gap_896"
        model = timm.create_model(
            model_name, pretrained=PRETRAINED, exportable=exportable
        ).eval()
        x = torch.randn(1, *model.default_cfg["input_size"])
        weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

        with TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            output = Path(directory) / "output"
            output.mkdir()
            slim = output / "slim.onnx"
            try:
                torch.onnx.export(model, x, str(source), opset_version=14, dynamo=False)
            except torch.onnx.errors.OnnxExporterError:
                # The legacy exporter cannot lower some TIMM operations (e.g. Unfold).
                torch.onnx.export(model, x, str(source), opset_version=18, dynamo=True)
            del model

            command = ["onnxslim", str(source), str(slim)]
            # Keep validation from reparsing hundreds of MB of inline protobuf data.
            external = weight_bytes >= 256 * 1024**2
            if external:
                command.append("--save-as-external-data")
            subprocess.run(command, check=True)
            onnx.checker.check_model(str(slim))
            if external:
                assert any(
                    path != slim and path.stat().st_size > 0
                    for path in output.iterdir()
                )


if __name__ == "__main__":
    # Run all batches even if an earlier one failed, then return a failing status.
    failed = False
    batches = [
        (
            "not timm_large and not timm_heavy and not timm_serial and not timm_giant",
            "auto",
        ),
        ("timm_large", "4"),
        ("timm_heavy", "2"),
        ("timm_serial", "1"),
    ]
    if os.environ.get("TIMM_INCLUDE_GIANTS") == "true":
        batches.append(("timm_giant", "1"))
    for selection, workers in batches:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:warnings",
                "-v",
                "--durations=5",
                "-n",
                workers,
                "-m",
                selection,
                __file__,
            ]
        )
        if result.returncode:
            failed = True
    sys.exit(int(failed))
