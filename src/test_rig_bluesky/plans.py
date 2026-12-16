import logging
import math
from collections.abc import Iterable
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
from bluesky.plans import count
from bluesky.protocols import Movable, Readable
from bluesky.utils import MsgGenerator
from dodal.common import inject

# from dodal.plan_stubs.data_session import attach_data_session_metadata_decorator
from ophyd_async.core import (
    DetectorTrigger,
    Device,
    Settings,
    SettingsProvider,
    StandardDetector,
    TriggerInfo,
    YamlSettingsProvider,
)
from ophyd_async.epics.pmac import PmacIO, PmacScanInfo, PmacTrajectoryFlyableLogic
from ophyd_async.fastcs.panda import (
    HDFPanda,
    ScanSpecInfo,
    ScanSpecSeqTableFlyableLogic,
    SeqBlock,
    apply_panda_settings,
)
from ophyd_async.plan_stubs import (
    apply_settings,
    apply_settings_if_different,
    retrieve_settings,
    store_settings,
)
from scanspec.specs import Fly, Spec

LOGGER = logging.getLogger(__name__)


class ScanType(StrEnum):
    """The type of scan to perform."""

    FLY = "fly"
    STEP = "step"


pmac = inject("pmac")
pandabrick = inject("pandabrick")


def save_settings(
    device: Device,
    design_name: str,
) -> MsgGenerator[None]:
    provider = _settings_provider()
    yield from store_settings(provider, design_name, device)


def load_settings(
    device: Device,
    design_name: str,
    whitelist_pvs: list[str] | None = None,
) -> MsgGenerator[None]:
    provider = _settings_provider()
    settings = yield from retrieve_settings(provider, design_name, device)
    if whitelist_pvs is None:
        settings_to_set = settings
    else:
        signal_values = {
            signal: value
            for signal, value in settings.items()
            if signal.name.replace(f"{device.name}-", "") in whitelist_pvs
        }
        settings_to_set = Settings(settings.device, signal_values)
    yield from apply_settings_if_different(settings_to_set, apply_settings)


def load_panda_settings(
    panda: HDFPanda,
    design_name: str,
    whitelist_pvs: list[str] | None = None,
) -> MsgGenerator[None]:
    provider = _settings_provider()
    settings = yield from retrieve_settings(provider, design_name, panda)
    if whitelist_pvs is None:
        settings_to_set = settings
    else:
        signal_values = {
            signal: value
            for signal, value in settings.items()
            if signal.name.replace(f"{panda.name}-", "") in whitelist_pvs
        }
        settings_to_set = Settings(settings.device, signal_values)
    yield from apply_settings_if_different(settings_to_set, apply_panda_settings)


def _settings_provider() -> SettingsProvider:
    baselines_directory = Path(__file__).parent / "baselines"
    return YamlSettingsProvider(baselines_directory)


def serialize_spec(spec: Spec[Any]) -> Any:
    """Render a Spec as something JSON-serializable, for scan metadata.

    Axes that are devices are written out by their ``name`` (e.g.
    ``"sample_stage-x"``), so consumers of the run's start document can tell
    which axis is which.
    """
    return spec.serialize()


def spec_metadata(spec: Spec[Any]) -> dict[str, Any]:
    """Start-document metadata describing a scan's spec.

    ``spec`` is the serialized spec and ``spec_version`` the version of scanspec
    that serialized it, so consumers know which format to read it with.
    """
    return {"spec": serialize_spec(spec), "spec_version": version("scanspec")}


def reshape_hints(
    spec: Spec[Any],
    fields: Iterable[str],
    *,
    readbacks_in_spec_frame: bool,
) -> dict[str, Any]:
    """Start-document hints for a generic tiled reshape route (``start["reshape"]``).

    They say what to show of a scan laid out along ``spec``, so that a run can be
    previewed as a grid with no further parameters.

    ``fields`` are the data keys to show (scalar per point). With
    ``readbacks_in_spec_frame`` each spec axis is recorded in the run under its own
    name, in the spec's coordinates, so that readback positions the points; otherwise
    no readback is known to be in the spec's frame, and the setpoints do.
    """
    hints: dict[str, Any] = {"fields": list(fields)}
    if readbacks_in_spec_frame:
        axes = [axis if isinstance(axis, str) else axis.name for axis in spec.axes()]
        hints["axes"] = [{"spec_axis": axis, "data_key": axis} for axis in axes]
        hints["positions"] = "readbacks"
    else:
        hints["positions"] = "setpoints"
    return hints


# @attach_data_session_metadata_decorator()
def snapshot(devices: list[Readable]) -> MsgGenerator[None]:
    """Capture a snapshot of the current state of the given devices.

    Useful as a smoke test for new hardware: it exercises device connection and
    the data-writing path without any triggering complexity.
    """
    yield from count(devices)


def fly_scan(
    spec: Spec[Movable],
    detector: StandardDetector,
    pmac: PmacIO = pmac,
    pandabrick: HDFPanda = pandabrick,
    exposure_time: float = 0.1,
    detector_deadtime: float = 2e-3 * 1.01,
    detector_trigger: DetectorTrigger = DetectorTrigger.EXTERNAL_EDGE,
    pandabrick_whitelist: list[str] | None = None,
    plan_name: str = "fly_scan",
    metadata: dict[str, Any] | None = None,
    pandabox: HDFPanda | None = None,
    diodes: Readable | None = None,
):
    """Fly scan a triggered detector along a spec."""
    # The pandabox captures the diode counts, which only mean something alongside
    # the amplifier range recorded from the diodes, so we need both or neither
    if pandabox is not None and diodes is None:
        raise ValueError("pandabox was given without diodes")
    if diodes is not None and pandabox is None:
        raise ValueError("diodes were given without pandabox")

    detectors = [detector] if pandabox is None else [pandabox, detector]

    yield from load_panda_settings(
        panda=pandabrick,
        design_name="pandabrick_baseline",
        whitelist_pvs=pandabrick_whitelist,
    )

    scan_frame_duration = exposure_time
    fly_spec = Fly(scan_frame_duration @ spec)  # type: ignore

    # Derived from the spec rather than passed in: if the two disagree the scan
    # either truncates or hangs waiting for frames that never arrive.
    num_points = math.prod(fly_spec.shape())

    table: SeqBlock = pandabrick.seq[1]  # type: ignore # noqa: SLF001

    pmac_scan_info = PmacScanInfo(spec=fly_spec, ramp_time=None, turnaround_time=None)  # type: ignore
    scan_spec_info = ScanSpecInfo(spec=fly_spec, deadtime=detector_deadtime)  # type: ignore

    # The trajectory and seq-table logics are bare FlyableLogic; wrap each in an
    # ephemeral StandardFlyable so the RunEngine can prepare/kickoff/complete it.
    pmac_flyer = PmacTrajectoryFlyableLogic(pmac).with_device(name="pmac_flyer")
    pandabrick_seq_flyer = ScanSpecSeqTableFlyableLogic(table).with_device(
        name="pandabrick_seq_flyer"
    )

    scan_frame_livetime = scan_frame_duration - detector_deadtime

    # Reproduce metadata present in spec_scan
    _md = {
        "plan_args": {
            "detectors": {det.name for det in [pandabrick, *detectors]},
            "spec": repr(fly_spec),
        },
        "plan_name": plan_name,
        "shape": fly_spec.shape(),
        **(metadata or {}),
    }

    # Prepare Panda file writer trigger info.
    # The PandA HDF writer takes EXTERNAL_LEVEL and the camera EXTERNAL_EDGE;
    # the difference is deliberate. Getting these wrong causes silent
    # frame-count mismatches.
    panda_hdf_info = TriggerInfo(
        number_of_events=num_points,
        trigger=DetectorTrigger.EXTERNAL_LEVEL,
        livetime=scan_frame_livetime,
        deadtime=detector_deadtime,
    )

    detector_info = TriggerInfo(
        number_of_events=num_points,
        trigger=detector_trigger,
        livetime=scan_frame_livetime,
        deadtime=detector_deadtime,
    )

    # @attach_data_session_metadata_decorator()
    @bpp.run_decorator(md=_md)
    @bpp.stage_decorator([pandabrick, pandabrick_seq_flyer, *detectors, pmac_flyer])
    def inner_plan():
        if diodes is not None:
            yield from bps.create(name="diodes")
            yield from bps.read(diodes)
            yield from bps.save()

        # Prepare pmac with the trajectory
        yield from bps.prepare(pmac_flyer, pmac_scan_info)
        # prepare sequencer table
        yield from bps.prepare(pandabrick_seq_flyer, scan_spec_info)
        # prepare panda and hdf writer once, at start of scan
        yield from bps.prepare(pandabrick, panda_hdf_info)
        if pandabox is not None:
            yield from bps.prepare(pandabox, panda_hdf_info)
        # prepare detector and info
        # waiting for this last prepare means all prepare functions will be complete
        yield from bps.prepare(detector, detector_info, wait=True)

        # Need to run this after detectors are prepared
        yield from bps.declare_stream(
            pandabrick, *detectors, name="primary", collect=True
        )

        # Start the detectors and hdf writers acquiring.
        # Configure the panda (seq table triggering).
        # create a group that is waited for before pmac_flyer kicked off on
        # its own with wait=true.
        yield from bps.kickoff(pandabrick)
        yield from bps.kickoff(pandabrick_seq_flyer)
        if pandabox is not None:
            yield from bps.kickoff(pandabox)
        yield from bps.kickoff(detector, wait=True)

        # Start the trajectory.
        yield from bps.kickoff(pmac_flyer, wait=True)

        # Wait for the scan to complete whilst continuously collecting the data.
        yield from bps.collect_while_completing(
            flyers=(
                pmac_flyer,
                pandabrick_seq_flyer,
                pandabrick,
                *detectors,
            ),
            dets=(
                pandabrick,
                *detectors,
            ),
            stream_name="primary",
            flush_period=0.5,
        )

    yield from inner_plan()
