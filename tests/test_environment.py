"""The Python environment: versions and the libraries the pipeline imports."""

import importlib
import sys

import pytest


def test_python_version():
    assert sys.version_info >= (3, 10)


def test_torch_version():
    import torch

    assert torch.__version__.startswith("2.5"), f"torch {torch.__version__}, the paper used 2.5.1"


@pytest.mark.parametrize("module", ["numpy", "scipy", "pandas", "h5py", "PIL", "tqdm", "colorlog"])
def test_third_party_import(module):
    importlib.import_module(module)


def test_artist_and_paint_import():
    import artist  # noqa: F401
    import paint  # noqa: F401
    from artist.io import paint_scenario_parser  # noqa: F401
    from artist.io.paint_calibration_parser import PaintCalibrationDataParser  # noqa: F401
    from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: F401
    from artist.scenario.scenario import Scenario  # noqa: F401
    from paint.data import StacClient  # noqa: F401
    from paint.data.dataset_splits import DatasetSplitter  # noqa: F401


def test_pipeline_modules_import():
    for module in (
        "config",
        "calibration.defaults",
        "calibration.train",
        "calibration.geometric_init",
        "artist_extensions.loss_functions_ext",
        "artist_extensions.projection_loss",
        "artist_extensions.contour_loss",
        "blocking_study.world",
        "blocking_study.screen_field",
        "blocking_study.score",
        "blocking_study.build_neighbourhood_scenario",
        "data.download",
        "data.heliostats",
        "run_calibration",
        "run_real",
        "run_simulated",
    ):
        importlib.import_module(module)


def test_torch_runs_a_gradient_step():
    import torch

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    (x**2).sum().backward()
    assert torch.allclose(x.grad, torch.tensor([2.0, 4.0]))
