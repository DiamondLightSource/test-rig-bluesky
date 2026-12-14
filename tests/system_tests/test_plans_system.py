import dodal.beamlines.b01_1 as b01_1
import pytest
from blueapi.service.model import TaskRequest
from bluesky import RunEngine
from scanspec.specs import Line

from test_rig_bluesky.plans import ScanType
from test_rig_bluesky.spectroscopy_plans import spectroscopy
from test_rig_bluesky.testing import BlueskyPlanRunner


def test_snapshot(
    bluesky_plan_runner: BlueskyPlanRunner, latest_commissioning_instrument_session: str
):
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="snapshot",
            params={
                "devices": [
                    "spectroscopy_detector",
                    "spectroscopy_stage",
                ]
            },
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=10,
    )
    assert events["FINISHED"][0]["scanDimensions"] == [1]


def test_spectroscopy_with_custom_trajectory(
    bluesky_plan_runner: BlueskyPlanRunner, latest_commissioning_instrument_session: str
):
    scan_spec = Line("spectroscopy_stage.x", 0.0, 5.0, 5) * Line(
        "spectroscopy_stage.y", 2.0, 5.0, 3
    )
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="spectroscopy",
            params={"spec": scan_spec.serialize(), "scan_type": ScanType.FLY.value},
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=60,
    )
    assert events["FINISHED"][0]["scanDimensions"] == [5, 3]


def test_demo_spectroscopy(
    bluesky_plan_runner: BlueskyPlanRunner, latest_commissioning_instrument_session: str
):
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="demo_spectroscopy",
            params={"scan_type": ScanType.STEP.value},
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=1000,
    )
    assert events["FINISHED"][0]["scanDimensions"] == [5, 5]


def test_demo_spectroscopy_with_custom_trajectory(
    bluesky_plan_runner: BlueskyPlanRunner, latest_commissioning_instrument_session: str
):
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="demo_spectroscopy",
            params={
                "scan_type": ScanType.STEP.value,
                "exposure_time": 0.05,
                "grid_size": 2.5,
                "grid_origin_y": 0.5,
            },
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=40,
    )
    assert events["FINISHED"][0]["scanDimensions"] == [5, 5]


def test_generic_count(
    bluesky_plan_runner: BlueskyPlanRunner, latest_commissioning_instrument_session: str
) -> None:
    bluesky_plan_runner.run(
        TaskRequest(
            name="count",
            params={
                "detectors": ["spectroscopy_detector"],
                "num": 5,
            },
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=10.0,
    )


def test_generic_scan(
    bluesky_plan_runner: BlueskyPlanRunner, latest_commissioning_instrument_session: str
) -> None:
    scan_spec = Line("spectroscopy_stage.x", 0.0, 5.0, 2) * Line(
        "spectroscopy_stage.y", 2.0, 5.0, 2
    )
    bluesky_plan_runner.run(
        TaskRequest(
            name="spec_scan",
            params={
                "detectors": ["spectroscopy_detector"],
                "spec": scan_spec.serialize(),
            },
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=40.0,
    )


@pytest.mark.control_system
def test_spectroscopy_re():
    run_engine = RunEngine()
    spectroscopy_detector = b01_1.spectroscopy_detector.build(connect_immediately=True)
    spectroscopy_stage = b01_1.spectroscopy_stage.build(connect_immediately=True)

    scan_spec = Line(spectroscopy_stage.y, 0, 5, 50) * Line(
        spectroscopy_stage.x, 2, 5, 30
    )

    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            spec=scan_spec,
            scan_type=ScanType.FLY,
        )
    )


def test_spectroscopy_step_scan(
    bluesky_plan_runner,
    latest_commissioning_instrument_session,
):
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="spectroscopy",
            params={"scan_type": ScanType.STEP.value},
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=20,
    )

    assert events["FINISHED"][0]["scanDimensions"] == [5]


def test_spectroscopy_fly_scan(
    bluesky_plan_runner,
    latest_commissioning_instrument_session,
):
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="spectroscopy",
            params={"scan_type": ScanType.FLY.value},
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=60,
    )

    assert events["FINISHED"][0]["scanDimensions"] == [5]


@pytest.mark.control_system
def test_spectroscopy_re_run_engine():
    run_engine = RunEngine()

    spectroscopy_detector = b01_1.spectroscopy_detector.build(connect_immediately=True)
    spectroscopy_stage = b01_1.spectroscopy_stage.build(connect_immediately=True)

    scan_spec = Line(spectroscopy_stage.y, 0, 5, 50) * Line(
        spectroscopy_stage.x, 2, 5, 30
    )

    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            spec=scan_spec,
            scan_type=ScanType.STEP,
        )
    )


@pytest.mark.parametrize(
    "scan_type, timeout",
    [(ScanType.STEP, 300), (ScanType.FLY, 120)],
)
def test_demo_tomography(
    bluesky_plan_runner: BlueskyPlanRunner,
    latest_commissioning_instrument_session: str,
    scan_type: ScanType,
    timeout: float,
):
    number_of_projections = 30
    events = bluesky_plan_runner.run(
        TaskRequest(
            name="demo_tomography",
            params={
                "scan_type": scan_type.value,
                "number_of_projections": number_of_projections,
            },
            instrument_session=latest_commissioning_instrument_session,
        ),
        timeout=timeout,
    )

    # The projections run is always the last, after any darks and flats
    assert events["FINISHED"][-1]["scanDimensions"] == [number_of_projections]
