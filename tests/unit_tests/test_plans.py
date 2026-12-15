import asyncio
import unittest.mock
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, patch

import bluesky.preprocessors as bpp
import dodal.beamlines.b01_1 as b01_1
import pytest
import yaml
from bluesky import RunEngine
from bluesky.plans import count
from bluesky.protocols import Movable
from bluesky.utils import Msg, MsgGenerator
from dodal.common.enums import ImageType
from dodal.devices.beamlines.b01_1.diodes import RGBDiodes
from dodal.devices.beamlines.b01_1.flip_mirror import FlipMirror
from dodal.devices.beamlines.b01_1.tomography_state import TomographyState
from dodal.devices.current_amplifiers import EnzLocumRange
from dodal.devices.motors import XThetaStage, XYZStage
from ophyd_async.core import (
    AsyncStatus,
    SignalRW,
    callback_on_mock_put,
    get_mock_put,
    init_devices,
    set_mock_value,
    soft_signal_rw,
)
from ophyd_async.epics.adaravis import AravisDetector
from ophyd_async.epics.adcore import NDFileHDF5IO
from ophyd_async.fastcs.panda import HDFPanda
from ophyd_async.testing import assert_emitted
from scanspec.specs import Line, Spec

import test_rig_bluesky
from test_rig_bluesky.plans import (
    ScanType,
    fly_scan,
    load_settings,
    save_settings,
    serialize_spec,
    snapshot,
)
from test_rig_bluesky.spectroscopy_plans import (
    PANDABOX_WHITELIST,
    demo_spectroscopy,
    spectroscopy,
)
from test_rig_bluesky.tomography_plans import (
    ALVIUM_DETECTOR_DEADTIME,
    ANGULAR_RANGE,
    DETECTOR_TRIGGER_SOURCE,
    GROUP_INDEX_KEY,
    GROUP_KEY,
    GROUP_SIZE_KEY,
    IMAGE_DATA_KEY,
    PANDA_THETA_DATASET,
    ROTATION_ANGLE_KEY,
    SAMPLE_IN_BEAM_H,
    SAMPLE_OUT_OF_BATH_H,
    SAMPLE_OUT_OF_BEAM_H,
    START_ANGLE,
    THETA_VELOCITY_MARGIN,
    _fly_frame_period,
    _tomography,
    darks,
    demo_tomography,
    flats,
    move_in_bath,
    move_out_bath,
    projections,
)


@pytest.fixture
def spectroscopy_detector(run_engine: RunEngine) -> AravisDetector:
    det = b01_1.spectroscopy_detector.build(connect_immediately=True, mock=True)
    _mock_detector_behavior(det)
    return det


@pytest.fixture
def spectroscopy_stage(run_engine: RunEngine) -> XYZStage:
    stage = b01_1.spectroscopy_stage.build(connect_immediately=True, mock=True)

    set_mock_value(stage.x.low_limit_travel, -10.0)
    set_mock_value(stage.x.high_limit_travel, 10.0)
    set_mock_value(stage.y.low_limit_travel, -10.0)
    set_mock_value(stage.y.high_limit_travel, 10.0)

    set_mock_value(stage.x.velocity, 1.0)
    set_mock_value(stage.y.velocity, 1.0)

    return stage


@pytest.fixture
def pandabrick(run_engine: RunEngine) -> HDFPanda:
    return b01_1.pandabrick.build(connect_immediately=True, mock=True)


@pytest.fixture
def pandabox(run_engine: RunEngine) -> HDFPanda:
    return b01_1.pandabox.build(connect_immediately=True, mock=True)


@pytest.fixture
def spectroscopy_diodes(run_engine: RunEngine) -> RGBDiodes:
    return b01_1.spectroscopy_diodes.build(connect_immediately=True, mock=True)


def _mock_detector_behavior(detector: AravisDetector) -> None:
    hdf = detector.get_plugin("hdf", NDFileHDF5IO)

    async def mock_acquisition() -> None:
        # Get number of images to capture per acquire
        num_images = await detector.driver.num_images.get_value()
        set_mock_value(hdf.num_capture, num_images)

        # Increment from current num captured to new value
        current_num_captured = await hdf.num_captured.get_value()
        for i in range(current_num_captured, current_num_captured + num_images + 1):
            set_mock_value(hdf.num_captured, i)

    async def on_acquire(acquire: bool) -> None:
        if acquire:
            asyncio.create_task(mock_acquisition())

    def on_capture(capture: bool) -> None:
        # Like the IOC, start counting from zero for each new file
        if capture:
            set_mock_value(hdf.num_captured, 0)

    set_mock_value(hdf.file_path_exists, True)
    callback_on_mock_put(detector.driver.acquire, on_acquire)
    callback_on_mock_put(hdf.capture, on_capture)


@patch("test_rig_bluesky.plans.YamlSettingsProvider")
def test_save_setting(
    mock_provider: Mock,
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
):
    # Provider needs to be async or the RunEngine will complain
    mock_provider.return_value = AsyncMock()
    run_engine(save_settings(spectroscopy_detector, design_name="test"))
    mock_provider.return_value.store.assert_called_once_with("test", ANY)


async def test_load_subset_of_settings(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
):
    run_engine(
        load_settings(
            spectroscopy_detector,
            design_name="spectroscopy_detector_baseline",
            whitelist_pvs=["driver-acquire_time"],
        )
    )

    assert await spectroscopy_detector.driver.acquire_time.get_value() == 0.1
    assert await spectroscopy_detector.roistat.channels[1].min_x.get_value() == 0  # type:ignore


async def test_load_settings(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
):
    run_engine(
        load_settings(
            spectroscopy_detector,
            design_name="spectroscopy_detector_baseline",
        )
    )

    assert await spectroscopy_detector.driver.acquire_period.get_value() == 0.021815
    assert await spectroscopy_detector.driver.num_images.get_value() == 1
    assert await spectroscopy_detector.roistat.channels[1].min_x.get_value() == 295  # type:ignore


def test_snapshot(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
):
    docs = defaultdict(list)
    run_engine.subscribe(lambda name, doc: docs[name].append(doc))

    run_engine(snapshot([spectroscopy_detector, spectroscopy_stage]))

    assert_emitted(
        docs, start=1, descriptor=1, stream_resource=1, stream_datum=1, event=1, stop=1
    )
    assert docs["stream_resource"][0].get("data_key") == "spectroscopy_detector"
    assert docs["event"][0]["data"] == {
        "spectroscopy_stage-x": 0.0,
        "spectroscopy_stage-y": 0.0,
        "spectroscopy_stage-z": 0.0,
    }


async def test_spectroscopy(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabrick: HDFPanda,
    spectroscopy_diodes: RGBDiodes,
):
    docs = defaultdict(list)
    run_engine.subscribe(lambda name, doc: docs[name].append(doc))

    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            pandabrick=pandabrick,
            spectroscopy_diodes=spectroscopy_diodes,
            spec=Line(spectroscopy_stage.y, 4.2, 6, 3)
            * Line(spectroscopy_stage.x, 0, 5, 10),
            exposure_time=0.2,
            scan_type=ScanType.STEP,
        )
    )

    assert await spectroscopy_detector.driver.acquire_time.get_value() == 0.2

    assert_emitted(
        docs,
        start=1,
        descriptor=1,
        stream_resource=4,
        stream_datum=4 * 30,
        event=30,
        stop=1,
    )


async def test_spectroscopy_defaults(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabrick: HDFPanda,
    spectroscopy_diodes: RGBDiodes,
):
    docs = defaultdict(list)
    run_engine.subscribe(lambda name, doc: docs[name].append(doc))

    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            pandabrick=pandabrick,
            spectroscopy_diodes=spectroscopy_diodes,
            scan_type=ScanType.STEP,
        )
    )

    assert await spectroscopy_detector.driver.acquire_time.get_value() == 0.1

    assert_emitted(
        docs,
        start=1,
        descriptor=1,
        stream_resource=4,
        stream_datum=4 * 5,
        event=5,
        stop=1,
    )


def test_spectroscopy_datasets(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabrick: HDFPanda,
    spectroscopy_diodes: RGBDiodes,
):
    docs = defaultdict(list)
    run_engine.subscribe(lambda name, doc: docs[name].append(doc))

    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            pandabrick=pandabrick,
            spectroscopy_diodes=spectroscopy_diodes,
            scan_type=ScanType.STEP,
        )
    )

    data_keys = [resource.get("data_key") for resource in docs["stream_resource"]]
    assert data_keys == ["spectroscopy_detector", "BlueTotal", "GreenTotal", "RedTotal"]
    assert docs["event"][0]["data"] == {
        "spectroscopy_stage-x": 0.0,
        "spectroscopy_stage-y": 0.0,
        "spectroscopy_stage-z": 0.0,
        "spectroscopy_diodes-red": 0,
        "spectroscopy_diodes-green": 0,
        "spectroscopy_diodes-blue": 0,
    }


async def test_spectroscopy_sets_exposure_time_and_acquire_period(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabrick: HDFPanda,
    spectroscopy_diodes: RGBDiodes,
):
    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            pandabrick=pandabrick,
            spectroscopy_diodes=spectroscopy_diodes,
            exposure_time=1.0,
            scan_type=ScanType.STEP,
        )
    )
    assert await spectroscopy_detector.driver.acquire_time.get_value() == 1.0
    assert (
        await spectroscopy_detector.driver.acquire_period.get_value() == 1.0 + 1961e-6
    )


def test_demo_spectroscopy():
    fake_detector = unittest.mock.MagicMock(name="fake_detector")
    fake_stage = unittest.mock.MagicMock(name="fake_stage")
    with unittest.mock.patch(
        "test_rig_bluesky.spectroscopy_plans.spectroscopy"
    ) as mock_spec:
        # Call the generator function and exhaust it
        generator = demo_spectroscopy(
            spectroscopy_detector=fake_detector,
            spectroscopy_stage=fake_stage,
            total_number_of_scan_points=25,
            scan_type=ScanType.FLY,
        )

        # Consume the generator so that the spectroscopy call is made
        for _ in generator:
            pass

    mock_spec.assert_called_once()
    called_kwargs = mock_spec.call_args.kwargs
    assert called_kwargs["spectroscopy_detector"] is fake_detector
    assert called_kwargs["spectroscopy_stage"] is fake_stage
    assert called_kwargs["spec"] == Line(fake_stage.y, 0.0, 5.0, 5) * ~Line(
        fake_stage.x, 0.0, 5.0, 5
    )
    assert called_kwargs["scan_type"] == ScanType.FLY


def test_serialize_spec_names_device_axes(spectroscopy_stage: XYZStage):
    spec = Line(spectroscopy_stage.y, 4.2, 6, 3) * Line(spectroscopy_stage.x, 0, 5, 10)

    serialized = serialize_spec(spec)

    assert serialized["outer"]["axis"] == spectroscopy_stage.y.name
    assert serialized["inner"]["axis"] == spectroscopy_stage.x.name
    assert Spec.deserialize(serialized).axes() == [
        spectroscopy_stage.y.name,
        spectroscopy_stage.x.name,
    ]


async def test_spectroscopy_sets_amplifier_range(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabrick: HDFPanda,
    spectroscopy_diodes: RGBDiodes,
):
    docs = defaultdict(list)
    run_engine.subscribe(lambda name, doc: docs[name].append(doc))

    run_engine(
        spectroscopy(
            spectroscopy_detector=spectroscopy_detector,
            spectroscopy_stage=spectroscopy_stage,
            pandabrick=pandabrick,
            spectroscopy_diodes=spectroscopy_diodes,
            amplifier_range=EnzLocumRange.RANGE_10NA,
            scan_type=ScanType.STEP,
        )
    )

    get_mock_put(spectroscopy_diodes.amplifier.range).assert_called_once_with(
        EnzLocumRange.RANGE_10NA
    )
    configuration = docs["descriptor"][0]["configuration"]["spectroscopy_diodes"]
    assert "spectroscopy_diodes-amplifier-range_max" in configuration["data"]


def test_spectroscopy_rejects_auto_amplifier_range(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    spectroscopy_diodes: RGBDiodes,
):
    set_mock_value(spectroscopy_diodes.amplifier.range, EnzLocumRange.AUTO)

    with pytest.raises(ValueError, match="Auto"):
        run_engine(
            spectroscopy(
                spectroscopy_detector=spectroscopy_detector,
                spectroscopy_stage=spectroscopy_stage,
                spectroscopy_diodes=spectroscopy_diodes,
                scan_type=ScanType.STEP,
            )
        )


def test_fly_scan_rejects_pandabox_without_diodes(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabox: HDFPanda,
):
    with pytest.raises(ValueError, match="pandabox was given without diodes"):
        run_engine(
            fly_scan(
                Line(spectroscopy_stage.x, 0, 5, 5),
                spectroscopy_detector,
                pandabox=pandabox,
            )
        )


def test_fly_scan_rejects_diodes_without_pandabox(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    spectroscopy_diodes: RGBDiodes,
):
    with pytest.raises(ValueError, match="diodes were given without pandabox"):
        run_engine(
            fly_scan(
                Line(spectroscopy_stage.x, 0, 5, 5),
                spectroscopy_detector,
                diodes=spectroscopy_diodes,
            )
        )


def test_spectroscopy_fly_scan_uses_pandabox_and_diodes(
    run_engine: RunEngine,
    spectroscopy_detector: AravisDetector,
    spectroscopy_stage: XYZStage,
    pandabrick: HDFPanda,
    pandabox: HDFPanda,
    spectroscopy_diodes: RGBDiodes,
):
    with (
        unittest.mock.patch(
            "test_rig_bluesky.spectroscopy_plans.load_panda_settings",
            return_value=iter(()),
        ) as mock_load_panda_settings,
        unittest.mock.patch(
            "test_rig_bluesky.spectroscopy_plans.fly_scan", return_value=iter(())
        ) as mock_fly_scan,
    ):
        run_engine(
            spectroscopy(
                spectroscopy_detector=spectroscopy_detector,
                spectroscopy_stage=spectroscopy_stage,
                pandabrick=pandabrick,
                pandabox=pandabox,
                spectroscopy_diodes=spectroscopy_diodes,
                scan_type=ScanType.FLY,
            )
        )

    mock_load_panda_settings.assert_called_once_with(
        panda=pandabox,
        design_name="pandabox_baseline",
        whitelist_pvs=PANDABOX_WHITELIST,
    )
    mock_fly_scan.assert_called_once()
    called_kwargs = mock_fly_scan.call_args.kwargs
    assert called_kwargs["pandabox"] is pandabox
    assert called_kwargs["diodes"] is spectroscopy_diodes


def test_pandabox_baseline_captures_diodes_under_their_names(
    spectroscopy_diodes: RGBDiodes,
):
    baseline = (
        Path(test_rig_bluesky.__file__).parent / "baselines/pandabox_baseline.yaml"
    )
    datasets = yaml.safe_load(baseline.read_text())

    assert datasets["fmc_in.val5_dataset"] == spectroscopy_diodes.red.name
    assert datasets["fmc_in.val6_dataset"] == spectroscopy_diodes.green.name
    assert datasets["fmc_in.val7_dataset"] == spectroscopy_diodes.blue.name


def test_pandabrick_baseline_captures_theta_under_the_rotation_angle_key():
    baseline = (
        Path(test_rig_bluesky.__file__).parent / "baselines/pandabrick_baseline.yaml"
    )
    datasets = yaml.safe_load(baseline.read_text())

    assert datasets["incenc.8.val_dataset"] == PANDA_THETA_DATASET


# ---- tomography -----------------------------------------------------------------


@pytest.fixture
def tomography_detector(run_engine: RunEngine) -> AravisDetector:
    det = b01_1.tomography_detector.build(connect_immediately=True, mock=True)
    _mock_detector_behavior(det)
    return det


@pytest.fixture
def tomography_stage(run_engine: RunEngine) -> XThetaStage:
    stage = b01_1.tomography_stage.build(connect_immediately=True, mock=True)

    set_mock_value(stage.x.low_limit_travel, -100.0)
    set_mock_value(stage.x.high_limit_travel, 100.0)
    set_mock_value(stage.x.velocity, 1.0)
    set_mock_value(stage.x.user_readback, 5.0)
    set_mock_value(stage.theta.low_limit_travel, -400.0)
    set_mock_value(stage.theta.high_limit_travel, 400.0)
    set_mock_value(stage.theta.velocity, 10.0)

    return stage


@pytest.fixture
def tomography_flip_mirror(run_engine: RunEngine) -> FlipMirror:
    mirror = b01_1.tomography_flip_mirror.build(connect_immediately=True, mock=True)
    set_mock_value(mirror.position, True)
    return mirror


@pytest.fixture
def spectroscopy_flip_mirror(run_engine: RunEngine) -> FlipMirror:
    mirror = b01_1.spectroscopy_flip_mirror.build(connect_immediately=True, mock=True)
    set_mock_value(mirror.position, True)
    return mirror


def _recorded(plan: MsgGenerator[Any]) -> tuple[MsgGenerator[Any], list[Msg]]:
    """Wrap plan so every message it yields is appended to the returned list."""
    messages: list[Msg] = []

    def record(msg: Msg) -> Msg:
        messages.append(msg)
        return msg

    return bpp.msg_mutator(plan, record), messages


def _run_and_record(
    run_engine: RunEngine, plan: MsgGenerator[Any]
) -> tuple[list[dict[str, Any]], list[Msg]]:
    """Run plan, returning the start documents and every message it yielded."""
    starts: list[dict[str, Any]] = []
    run_engine.subscribe(lambda name, doc: starts.append(doc), "start")
    recorded_plan, messages = _recorded(plan)
    run_engine(recorded_plan)
    return starts, messages


# ---- generic tomography plan ----------------------------------------------------


class _FakeState(Movable[ImageType]):
    """A state that moves nothing, standing in for a rig's TomographyState."""

    def __init__(self) -> None:
        self.name = "fake_state"
        self.parent = None

    @AsyncStatus.wrap
    async def set(self, value: ImageType) -> None:
        pass


@pytest.fixture
async def soft_signal() -> SignalRW[float]:
    async with init_devices():
        soft_signal = soft_signal_rw(float)
    return soft_signal


def test_tomography_takes_each_acquisition_in_order_as_its_own_run(
    run_engine: RunEngine, soft_signal: SignalRW[float]
):
    state = _FakeState()

    def acquire_projections(metadata: dict[str, Any]) -> MsgGenerator[None]:
        yield from count([soft_signal], num=4, md=metadata)

    # Flats before and after the projections, with a different count each time
    starts, messages = _run_and_record(
        run_engine,
        _tomography(
            state,
            [
                darks([soft_signal], 2),
                flats([soft_signal], 3),
                projections(acquire_projections),
                flats([soft_signal], 5),
            ],
            image_data_key="images",
            metadata={"sample": "rock"},
        ),
    )

    assert [start["image_type"] for start in starts] == [
        "dark",
        "flat",
        "projection",
        "flat",
    ]
    # NeXus NXtomo image_key: 2 dark, 1 flat, 0 projection
    assert [start["image_key"] for start in starts] == [2, 1, 0, 1]
    assert [start["num_points"] for start in starts] == [2, 3, 4, 5]
    assert all(start["sample"] == "rock" for start in starts)
    assert all(start[IMAGE_DATA_KEY] == "images" for start in starts)
    # One group key, shared by every run, which also records its position in
    # the group and the group's size
    assert len({start[GROUP_KEY] for start in starts}) == 1
    assert [start[GROUP_INDEX_KEY] for start in starts] == [0, 1, 2, 3]
    assert all(start[GROUP_SIZE_KEY] == 4 for start in starts)

    # Each run is preceded by moving the state to its image type
    moves_and_opens = [
        (msg.command, msg.args)
        for msg in messages
        if msg.command == "open_run" or msg.obj is state
    ]
    assert moves_and_opens == [
        ("set", (ImageType.DARK,)),
        ("open_run", ()),
        ("set", (ImageType.FLAT,)),
        ("open_run", ()),
        ("set", (ImageType.PROJECTION,)),
        ("open_run", ()),
        ("set", (ImageType.FLAT,)),
        ("open_run", ()),
    ]


def test_tomography_rejects_no_acquisitions(run_engine: RunEngine):
    with pytest.raises(ValueError, match="at least one acquisition"):
        run_engine(_tomography(_FakeState(), [], image_data_key="images"))


@pytest.mark.parametrize("acquisition", [darks, flats])
@pytest.mark.parametrize("num", [0, -1])
def test_counted_acquisitions_reject_fewer_than_one_image(
    acquisition: Callable[..., Any], num: int, soft_signal: SignalRW[float]
):
    with pytest.raises(ValueError, match="at least 1"):
        acquisition([soft_signal], num)


# ---- demo_tomography ------------------------------------------------------------


@pytest.fixture
async def tomography_state(
    tomography_stage: XThetaStage,
    tomography_flip_mirror: FlipMirror,
    spectroscopy_flip_mirror: FlipMirror,
) -> TomographyState:
    # As the b01_1 factory builds it, but around the same mock stage and mirrors
    # the tests check. Its sample positions start unset, as on the rig.
    state = TomographyState(
        tomography_stage,
        tomography_flip_mirror,
        spectroscopy_flip_mirror,
        name="tomography_state",
    )
    await state.connect(mock=True)
    return state


@pytest.fixture
def tomography_devices(
    tomography_detector: AravisDetector,
    tomography_stage: XThetaStage,
    tomography_state: TomographyState,
    pandabrick: HDFPanda,
) -> dict[str, Any]:
    return {
        "detector": tomography_detector,
        "stage": tomography_stage,
        "state": tomography_state,
        "pandabrick": pandabrick,
    }


def test_demo_tomography_step_scan(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_stage: XThetaStage,
):
    descriptors: list[dict[str, Any]] = []
    run_engine.subscribe(lambda name, doc: descriptors.append(doc), "descriptor")
    starts, messages = _run_and_record(
        run_engine,
        demo_tomography(
            **tomography_devices, number_of_projections=30, scan_type=ScanType.STEP
        ),
    )

    # Darks, flats, then projections, as one group of three runs
    assert [start["image_type"] for start in starts] == ["dark", "flat", "projection"]
    assert [start[GROUP_INDEX_KEY] for start in starts] == [0, 1, 2]
    assert all(start[GROUP_SIZE_KEY] == 3 for start in starts)
    projections = starts[-1]
    assert projections["num_points"] == 30

    # The metadata names the data keys the images and angles are recorded under
    (projections_descriptor,) = (
        doc for doc in descriptors if doc["run_start"] == projections["uid"]
    )
    data_keys = projections_descriptor["data_keys"]
    assert projections[IMAGE_DATA_KEY] in data_keys
    assert projections[ROTATION_ANGLE_KEY] in data_keys
    assert projections[ROTATION_ANGLE_KEY] == tomography_stage.theta.name

    # Move to the start, take the 30 projections, then wind back to the start
    theta_sets = [
        msg.args[0]
        for msg in messages
        if msg.command == "set" and msg.obj is tomography_stage.theta
    ]
    step = ANGULAR_RANGE / 30
    projection_angles = [START_ANGLE + step * i for i in range(30)]
    assert theta_sets[0] == START_ANGLE
    assert theta_sets[1:-1] == pytest.approx(projection_angles)
    assert theta_sets[-1] == START_ANGLE


def test_demo_tomography_sets_sample_positions_before_moving_the_state(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_state: TomographyState,
    tomography_stage: XThetaStage,
):
    _, messages = _run_and_record(
        run_engine,
        demo_tomography(
            **tomography_devices, number_of_projections=30, scan_type=ScanType.STEP
        ),
    )

    sets = [(msg.obj, msg.args) for msg in messages if msg.command == "set"]
    first_state_move = next(
        i for i, (obj, _) in enumerate(sets) if obj is tomography_state
    )
    before = sets[:first_state_move]
    assert (tomography_state.sample_in_h, (SAMPLE_IN_BEAM_H,)) in before
    assert (tomography_state.sample_out_h, (SAMPLE_OUT_OF_BEAM_H,)) in before

    # The state then moves the sample out for darks and flats, in for projections
    sample_x_moves = [
        call.args[0]
        for call in get_mock_put(tomography_stage.x.user_setpoint).mock_calls
    ]
    assert sample_x_moves == [
        SAMPLE_OUT_OF_BEAM_H,
        SAMPLE_OUT_OF_BEAM_H,
        SAMPLE_IN_BEAM_H,
    ]


@pytest.mark.parametrize(
    "exposure_time, max_velocity, expected_period",
    [
        # Detector-limited: exposure plus the detector's deadtime
        (0.2, 1000.0, 0.2 + ALVIUM_DETECTOR_DEADTIME),
        (0.001, 1000.0, 0.001 + ALVIUM_DETECTOR_DEADTIME),
        # Motor-limited: a 1 degree step at 90% of 10 deg/s
        (0.001, 10.0, 1 / (10.0 * THETA_VELOCITY_MARGIN)),
    ],
)
def test_fly_frame_period_is_as_short_as_the_detector_and_motor_allow(
    exposure_time: float, max_velocity: float, expected_period: float
):
    assert _fly_frame_period(
        exposure_time, angular_step=1.0, max_velocity=max_velocity
    ) == pytest.approx(expected_period)


def test_fly_frame_period_rejects_an_unset_max_velocity():
    with pytest.raises(ValueError, match="max_velocity must be positive"):
        _fly_frame_period(0.1, angular_step=1.0, max_velocity=0.0)


@pytest.mark.parametrize(
    "exposure_time, max_velocity",
    [(0.2, 1000.0), (0.001, 1000.0), (0.001, 10.0)],
)
async def test_demo_tomography_fly_scan(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_detector: AravisDetector,
    tomography_stage: XThetaStage,
    exposure_time: float,
    max_velocity: float,
):
    set_mock_value(tomography_stage.theta.max_velocity, max_velocity)
    with patch(
        "test_rig_bluesky.tomography_plans.fly_scan", return_value=iter(())
    ) as mock_fly_scan:
        run_engine(
            demo_tomography(
                **tomography_devices,
                number_of_projections=30,
                exposure_time=exposure_time,
                scan_type=ScanType.FLY,
            )
        )

    kwargs = mock_fly_scan.call_args.kwargs
    assert kwargs["metadata"][IMAGE_DATA_KEY] == tomography_detector.name
    assert kwargs["metadata"][ROTATION_ANGLE_KEY] == PANDA_THETA_DATASET
    assert kwargs["detector_trigger_source"] == DETECTOR_TRIGGER_SOURCE
    # Each projection takes the shortest period the detector and motor allow
    frame_period = _fly_frame_period(exposure_time, ANGULAR_RANGE / 30, max_velocity)
    assert kwargs["exposure_time"] == pytest.approx(frame_period)
    # fly_scan exposes for exposure_time - detector_deadtime: the requested
    # exposure, however long the period
    assert kwargs["exposure_time"] - kwargs["detector_deadtime"] == pytest.approx(
        exposure_time
    )
    assert kwargs["detector_deadtime"] >= ALVIUM_DETECTOR_DEADTIME - 1e-12
    # Never faster than the margin below the motor's max_velocity
    assert ANGULAR_RANGE / 30 / frame_period <= max_velocity * THETA_VELOCITY_MARGIN
    # Darks and flats are exposed for the same time as the projections
    assert await tomography_detector.driver.acquire_time.get_value() == pytest.approx(
        exposure_time
    )


def test_demo_tomography_fly_scan_fails_before_acquiring_if_max_velocity_unset(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_stage: XThetaStage,
):
    set_mock_value(tomography_stage.theta.max_velocity, 0.0)
    starts: list[dict[str, Any]] = []
    run_engine.subscribe(lambda name, doc: starts.append(doc), "start")
    with pytest.raises(ValueError, match="max_velocity must be positive"):
        run_engine(
            demo_tomography(
                **tomography_devices, number_of_projections=30, scan_type=ScanType.FLY
            )
        )
    assert starts == []


@pytest.mark.parametrize(
    "plan, position",
    [(move_in_bath, SAMPLE_OUT_OF_BEAM_H), (move_out_bath, SAMPLE_OUT_OF_BATH_H)],
)
def test_bath_plans_move_only_the_sample_x(
    run_engine: RunEngine,
    tomography_stage: XThetaStage,
    plan: Callable[[XThetaStage], MsgGenerator[None]],
    position: float,
):
    _, messages = _run_and_record(run_engine, plan(tomography_stage))

    sets = [(msg.obj, msg.args) for msg in messages if msg.command == "set"]
    assert sets == [(tomography_stage.x, (position,))]
    assert [
        call.args[0]
        for call in get_mock_put(tomography_stage.x.user_setpoint).mock_calls
    ] == [position]


def test_demo_tomography_winds_back_when_the_scan_fails(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_stage: XThetaStage,
):
    def failing_spec_scan(*args: Any, **kwargs: Any) -> MsgGenerator[None]:
        yield Msg("null")
        raise RuntimeError("scan failed")

    plan, messages = _recorded(
        demo_tomography(
            **tomography_devices, number_of_projections=30, scan_type=ScanType.STEP
        )
    )
    with (
        patch("test_rig_bluesky.tomography_plans.spec_scan", failing_spec_scan),
        pytest.raises(RuntimeError, match="scan failed"),
    ):
        run_engine(plan)

    last_set = [msg for msg in messages if msg.command == "set"][-1]
    assert last_set.obj is tomography_stage.theta
    assert last_set.args == (START_ANGLE,)
