import asyncio
import unittest.mock
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, patch

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
import dodal.beamlines.b01_1 as b01_1
import pytest
import yaml
from bluesky import RunEngine
from bluesky.plans import count
from bluesky.protocols import Movable
from bluesky.utils import Msg, MsgGenerator
from dodal.devices.beamlines.b01_1.diodes import RGBDiodes
from dodal.devices.beamlines.b01_1.flip_mirror import FlipMirror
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
from test_rig_bluesky import tomography_plans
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
    DETECTOR_TRIGGER,
    DETECTOR_TRIGGER_SOURCE,
    PANDA_WHITELIST,
    SAMPLE_IN_H,
    SAMPLE_OUT_H,
    START_ANGLE,
    AcquireProjections,
    ImageType,
    TomographyState,
    _tomography,
    demo_tomography,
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


# ---- TomographyState ------------------------------------------------------------


@pytest.fixture
def tomography_state(
    tomography_stage: XThetaStage,
    tomography_flip_mirror: FlipMirror,
    spectroscopy_flip_mirror: FlipMirror,
) -> TomographyState:
    return TomographyState(
        tomography_stage,
        tomography_flip_mirror,
        spectroscopy_flip_mirror,
        sample_in_h=SAMPLE_IN_H,
        sample_out_h=SAMPLE_OUT_H,
        name="tomography_state",
    )


@pytest.mark.parametrize(
    "image_type, expected_h, expected_light",
    [
        (ImageType.DARK, SAMPLE_OUT_H, False),
        (ImageType.FLAT, SAMPLE_OUT_H, True),
        (ImageType.PROJECTION, SAMPLE_IN_H, True),
    ],
)
def test_tomography_state_moves_the_rig_for_each_image_type(
    run_engine: RunEngine,
    tomography_state: TomographyState,
    tomography_stage: XThetaStage,
    tomography_flip_mirror: FlipMirror,
    spectroscopy_flip_mirror: FlipMirror,
    image_type: ImageType,
    expected_h: float,
    expected_light: bool,
):
    # Start from the opposite of where each image type should leave the rig
    set_mock_value(tomography_flip_mirror.position, not expected_light)

    run_engine(bps.mv(tomography_state, image_type))

    x_setpoints = get_mock_put(tomography_stage.x.user_setpoint).call_args_list
    assert [call.args[0] for call in x_setpoints] == [expected_h]
    assert (
        get_mock_put(tomography_flip_mirror.position).call_args.args[0]
        is expected_light
    )
    # The spectroscopy mirror is always flipped out of the way
    assert get_mock_put(spectroscopy_flip_mirror.position).call_args.args[0] is False


def test_tomography_state_does_not_adopt_the_devices_it_moves(
    tomography_state: TomographyState,
    tomography_stage: XThetaStage,
    tomography_flip_mirror: FlipMirror,
):
    assert list(tomography_state.children()) == []
    assert tomography_stage.name == "tomography_stage"
    assert tomography_flip_mirror.name == "tomography_flip_mirror"


# ---- generic tomography plan ----------------------------------------------------


class _FakeState(Movable[ImageType]):
    """Records the image types it is moved to."""

    def __init__(self) -> None:
        self.name = "fake_state"
        self.parent = None
        self.visited: list[ImageType] = []

    @AsyncStatus.wrap
    async def set(self, value: ImageType) -> None:
        self.visited.append(value)


@pytest.fixture
def fake_state() -> _FakeState:
    return _FakeState()


@pytest.fixture
async def soft_signal() -> SignalRW[float]:
    async with init_devices():
        soft_signal = soft_signal_rw(float)
    return soft_signal


def _count_projections(detector: SignalRW[float], num: int = 4) -> AcquireProjections:
    def acquire(metadata: dict[str, Any]) -> MsgGenerator[None]:
        yield from count([detector], num=num, md=metadata)

    return acquire


def test_tomography_takes_darks_then_flats_then_projections_by_default(
    run_engine: RunEngine, soft_signal: SignalRW[float], fake_state: _FakeState
):
    starts, messages = _run_and_record(
        run_engine,
        _tomography(
            soft_signal,
            fake_state,
            _count_projections(soft_signal),
            num_darks=2,
            num_flats=3,
            metadata={"sample": "rock"},
        ),
    )

    darks, flats, projections = starts
    assert [start["image_type"] for start in starts] == ["dark", "flat", "projection"]
    # NeXus NXtomo image_key: 2 dark, 1 flat, 0 projection
    assert [start["image_key"] for start in starts] == [2, 1, 0]
    assert [start["num_points"] for start in starts] == [2, 3, 4]
    assert all(start["sample"] == "rock" for start in starts)
    # One group key, shared by every run
    assert len({start["tomography_group"] for start in starts}) == 1
    assert projections["darks_uid"] == darks["uid"]
    assert projections["flats_uid"] == flats["uid"]

    # Each run is preceded by moving the state to its image type
    moves_and_opens = [
        (msg.command, msg.args)
        for msg in messages
        if msg.command == "open_run" or msg.obj is fake_state
    ]
    assert moves_and_opens == [
        ("set", (ImageType.DARK,)),
        ("open_run", ()),
        ("set", (ImageType.FLAT,)),
        ("open_run", ()),
        ("set", (ImageType.PROJECTION,)),
        ("open_run", ()),
    ]


def test_tomography_follows_a_custom_order(
    run_engine: RunEngine, soft_signal: SignalRW[float], fake_state: _FakeState
):
    starts, _ = _run_and_record(
        run_engine,
        _tomography(
            soft_signal,
            fake_state,
            _count_projections(soft_signal),
            num_darks=2,
            num_flats=3,
            order=(ImageType.FLAT, ImageType.PROJECTION, ImageType.DARK),
        ),
    )

    flats, projections, darks = starts
    assert [start["image_type"] for start in starts] == ["flat", "projection", "dark"]
    assert fake_state.visited == [ImageType.FLAT, ImageType.PROJECTION, ImageType.DARK]
    assert len({start["tomography_group"] for start in starts}) == 1
    # Only calibration taken before the projections can be linked from them
    assert projections["flats_uid"] == flats["uid"]
    assert "darks_uid" not in projections


@pytest.mark.parametrize(
    "num_darks, num_flats, expected_image_types, expected_uid_keys",
    [
        (None, 2, ["flat", "projection"], {"flats_uid"}),
        (2, None, ["dark", "projection"], {"darks_uid"}),
    ],
)
def test_tomography_skips_darks_or_flats_given_none(
    run_engine: RunEngine,
    soft_signal: SignalRW[float],
    fake_state: _FakeState,
    num_darks: int | None,
    num_flats: int | None,
    expected_image_types: list[str],
    expected_uid_keys: set[str],
):
    starts, _ = _run_and_record(
        run_engine,
        _tomography(
            soft_signal,
            fake_state,
            _count_projections(soft_signal),
            num_darks=num_darks,
            num_flats=num_flats,
        ),
    )

    assert [start["image_type"] for start in starts] == expected_image_types
    assert {"darks_uid", "flats_uid"} & starts[-1].keys() == expected_uid_keys
    # A skipped image type's state is not visited either
    assert fake_state.visited == [ImageType(key) for key in expected_image_types]


def test_tomography_takes_no_darks_or_flats_by_default(
    run_engine: RunEngine, soft_signal: SignalRW[float], fake_state: _FakeState
):
    starts, _ = _run_and_record(
        run_engine,
        _tomography(soft_signal, fake_state, _count_projections(soft_signal)),
    )

    assert [start["image_type"] for start in starts] == ["projection"]
    assert fake_state.visited == [ImageType.PROJECTION]


def test_tomography_takes_only_darks_and_flats_without_acquire_projections(
    run_engine: RunEngine, soft_signal: SignalRW[float], fake_state: _FakeState
):
    starts, _ = _run_and_record(
        run_engine,
        _tomography(soft_signal, fake_state, num_darks=2, num_flats=3),
    )

    darks, flats = starts
    assert [start["image_type"] for start in starts] == ["dark", "flat"]
    assert [start["num_points"] for start in starts] == [2, 3]
    assert darks["tomography_group"] == flats["tomography_group"]
    # The projection state is not visited either
    assert fake_state.visited == [ImageType.DARK, ImageType.FLAT]


@pytest.mark.parametrize(
    "with_projections, kwargs, match",
    [
        (True, {"num_darks": 0}, "num_darks must be at least 1, or None"),
        (True, {"num_flats": 0}, "num_flats must be at least 1, or None"),
        (True, {"num_darks": -1}, "num_darks must be at least 1, or None"),
        (
            True,
            {"order": (ImageType.PROJECTION, ImageType.PROJECTION)},
            "must not repeat",
        ),
        (
            True,
            {
                "num_darks": 1,
                "order": (ImageType.DARK, ImageType.PROJECTION, ImageType.DARK),
            },
            "must not repeat",
        ),
        # Nothing requested at all
        (False, {}, "Nothing to collect"),
        # Projections requested, but not in the order
        (True, {"order": (ImageType.DARK, ImageType.FLAT)}, "Nothing to collect"),
        # Darks requested, but not in the order
        (False, {"num_darks": 2, "order": (ImageType.FLAT,)}, "Nothing to collect"),
    ],
)
def test_tomography_rejects_invalid_arguments_before_doing_anything(
    soft_signal: SignalRW[float],
    fake_state: _FakeState,
    with_projections: bool,
    kwargs: dict[str, Any],
    match: str,
):
    acquire_projections = _count_projections(soft_signal) if with_projections else None
    plan = _tomography(soft_signal, fake_state, acquire_projections, **kwargs)

    with pytest.raises(ValueError, match=match):
        next(plan)
    assert fake_state.visited == []


def test_tomography_passes_projections_metadata_to_acquire_projections(
    run_engine: RunEngine, soft_signal: SignalRW[float], fake_state: _FakeState
):
    received: list[dict[str, Any]] = []

    def acquire(metadata: dict[str, Any]) -> MsgGenerator[None]:
        received.append(metadata)
        yield Msg("null")

    starts, _ = _run_and_record(
        run_engine,
        _tomography(
            soft_signal,
            fake_state,
            acquire,
            num_darks=1,
            num_flats=1,
            metadata={"sample": "rock"},
        ),
    )

    darks, flats = starts
    (metadata,) = received
    assert metadata == {
        "sample": "rock",
        "tomography_group": darks["tomography_group"],
        "image_type": "projection",
        "image_key": 0,
        "darks_uid": darks["uid"],
        "flats_uid": flats["uid"],
    }


# ---- demo_tomography ------------------------------------------------------------


@pytest.fixture
def tomography_devices(
    tomography_detector: AravisDetector,
    tomography_stage: XThetaStage,
    tomography_flip_mirror: FlipMirror,
    spectroscopy_flip_mirror: FlipMirror,
    pandabrick: HDFPanda,
) -> dict[str, Any]:
    return {
        "detector": tomography_detector,
        "stage": tomography_stage,
        "tomography_flip_mirror": tomography_flip_mirror,
        "spectroscopy_flip_mirror": spectroscopy_flip_mirror,
        "pandabrick": pandabrick,
    }


async def test_demo_tomography_step_scan(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_detector: AravisDetector,
    tomography_stage: XThetaStage,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(tomography_plans, "START_ANGLE", 10.0)
    monkeypatch.setattr(tomography_plans, "ANGULAR_RANGE", 90.0)
    monkeypatch.setattr(tomography_plans, "NUM_DARKS", 2)
    monkeypatch.setattr(tomography_plans, "NUM_FLATS", 1)

    starts, messages = _run_and_record(
        run_engine,
        demo_tomography(
            **tomography_devices,
            number_of_projections=30,
            exposure_time=0.2,
            metadata={"sample": "rock"},
            scan_type=ScanType.STEP,
        ),
    )

    darks, flats, projections = starts
    assert [start["image_type"] for start in starts] == ["dark", "flat", "projection"]
    assert [start["num_points"] for start in starts] == [2, 1, 30]
    assert all(start["sample"] == "rock" for start in starts)
    assert projections["darks_uid"] == darks["uid"]
    assert projections["flats_uid"] == flats["uid"]
    assert projections["spec"]["start"] == 10.0
    assert projections["spec"]["stop"] == 97.0
    assert projections["spec"]["num"] == 30

    # The rig's state is what moves between runs
    state_moves = [
        msg.args[0] for msg in messages if isinstance(msg.obj, TomographyState)
    ]
    assert state_moves == [ImageType.DARK, ImageType.FLAT, ImageType.PROJECTION]

    # Initial move to the start, the 30 projections, then the wind back
    theta_sets = [
        msg.args[0]
        for msg in messages
        if msg.command == "set" and msg.obj is tomography_stage.theta
    ]
    assert theta_sets[0] == 10.0
    assert theta_sets[1:-1] == pytest.approx([10.0 + 3.0 * i for i in range(30)])
    assert theta_sets[-1] == 10.0
    assert messages[-1].command == "wait"
    assert messages[-1].kwargs["group"] == "wind_back"

    assert await tomography_detector.driver.acquire_time.get_value() == 0.2
    assert await tomography_stage.x.user_setpoint.get_value() == SAMPLE_IN_H


def test_demo_tomography_takes_no_darks_or_flats_by_default(
    run_engine: RunEngine, tomography_devices: dict[str, Any]
):
    starts, _ = _run_and_record(
        run_engine,
        demo_tomography(
            **tomography_devices, number_of_projections=30, scan_type=ScanType.STEP
        ),
    )

    assert [start["image_type"] for start in starts] == ["projection"]


async def test_demo_tomography_fly_scan_uses_the_alvium_and_pandabrick_settings(
    run_engine: RunEngine,
    tomography_devices: dict[str, Any],
    tomography_detector: AravisDetector,
    pandabrick: HDFPanda,
):
    with patch(
        "test_rig_bluesky.tomography_plans.fly_scan", return_value=iter(())
    ) as mock_fly_scan:
        run_engine(
            demo_tomography(
                **tomography_devices,
                number_of_projections=30,
                exposure_time=0.2,
                scan_type=ScanType.FLY,
            )
        )

    mock_fly_scan.assert_called_once()
    (spec, detector), kwargs = mock_fly_scan.call_args
    assert detector is tomography_detector
    assert spec.serialize()["num"] == 30
    assert kwargs["pandabrick"] is pandabrick
    assert kwargs["exposure_time"] == 0.2
    assert kwargs["detector_deadtime"] == ALVIUM_DETECTOR_DEADTIME
    assert kwargs["detector_trigger"] == DETECTOR_TRIGGER
    assert kwargs["detector_trigger_source"] == DETECTOR_TRIGGER_SOURCE
    assert kwargs["pandabrick_whitelist"] == PANDA_WHITELIST
    assert kwargs["metadata"]["image_type"] == "projection"
    assert kwargs["metadata"]["image_key"] == 0
    # Darks and flats are exposed for as long as the fly scan's frames
    assert await tomography_detector.driver.acquire_time.get_value() == pytest.approx(
        0.2 - ALVIUM_DETECTOR_DEADTIME
    )


def test_demo_tomography_rejects_an_unsupported_scan_type(
    run_engine: RunEngine, tomography_devices: dict[str, Any]
):
    with pytest.raises(ValueError, match="Unsupported scan type"):
        run_engine(
            demo_tomography(
                **tomography_devices,
                number_of_projections=30,
                scan_type="sideways",  # type: ignore
            )
        )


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
    assert last_set.kwargs["group"] == "wind_back"
