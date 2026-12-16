"""Bluesky plans for spectroscopy experiments."""

import logging
import math
from typing import Any

import bluesky.plan_stubs as bps
from bluesky.protocols import Movable
from bluesky.utils import MsgGenerator
from dodal.common import inject
from dodal.devices.beamlines.b01_1.diodes import RGBDiodes
from dodal.devices.current_amplifiers import EnzLocumRange
from dodal.devices.motors import XYZStage
from dodal.plans import spec_scan
from ophyd_async.epics.adaravis import AravisDetector
from ophyd_async.epics.adcore import (
    NDAttributeDataType,
    NDAttributeParam,
    NDROIStatNIO,
    setup_ndattributes,
)
from ophyd_async.epics.pmac import PmacIO
from ophyd_async.fastcs.panda import HDFPanda
from scanspec.specs import Line, Spec

from .plans import (
    ScanType,
    fly_scan,
    load_panda_settings,
    load_settings,
    pandabrick,
    pmac,
    reshape_hints,
    spec_metadata,
)

LOGGER = logging.getLogger(__name__)

spectroscopy_detector = inject("spectroscopy_detector")
spectroscopy_diodes = inject("spectroscopy_diodes")
pandabox = inject("pandabox")
sample_stage = inject("spectroscopy_stage")

# The encoder entries map to specific axes, so despite the PandA being shared
# hardware this list is spectroscopy's.
PANDA_WHITELIST = ["incenc-3-val_dataset", "incenc-2-val_dataset"]

# Only the diode channels, so the rest of the pandabox's setup is left alone
PANDABOX_WHITELIST = [
    "fmc_in-val5_capture",
    "fmc_in-val5_dataset",
    "fmc_in-val6_capture",
    "fmc_in-val6_dataset",
    "fmc_in-val7_capture",
    "fmc_in-val7_dataset",
]

MANTA_ACQUIRE_PERIOD_PAD = 1961e-6
MANTA_DETECTOR_DEADTIME = 2e-3 * 1.01

# Maximum safe velocity of the sample stage, in mm/s.
MAX_STAGE_VELOCITY = 10.0


def spectroscopy(
    spectroscopy_detector: AravisDetector = spectroscopy_detector,
    sample_stage: XYZStage = sample_stage,
    pmac: PmacIO = pmac,
    pandabrick: HDFPanda = pandabrick,
    pandabox: HDFPanda = pandabox,
    spectroscopy_diodes: RGBDiodes = spectroscopy_diodes,
    spec: Spec[Movable] | None = None,
    exposure_time: float = 0.1,
    amplifier_range: EnzLocumRange | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    scan_type: ScanType,
) -> MsgGenerator[None]:
    """Do a spectroscopy scan, acquiring from the camera and the RGB diodes."""
    # The range is only recorded once per scan, as configuration, so it must not
    # change between points
    scan_range = amplifier_range or (
        yield from bps.rd(spectroscopy_diodes.amplifier.range)
    )
    if scan_range == EnzLocumRange.AUTO:
        raise ValueError("The diode amplifier must be on a fixed range, not Auto")

    if amplifier_range is not None:
        yield from bps.abs_set(
            spectroscopy_diodes.amplifier.range, amplifier_range, wait=True
        )

    yield from load_settings(
        device=spectroscopy_detector,
        design_name="spectroscopy_detector_baseline",
        whitelist_pvs=[
            "hdf-nd_array_port",
            "hdf-enable_callbacks",
            "driver-acquire",
            "driver-trigger_mode",
            "driver-trigger_source",
            "roistat-channels-array_counter",
            "roistat-channels-1-min_x",
            "roistat-channels-1-min_y",
            "roistat-channels-1-name_",
            "roistat-channels-1-size_x",
            "roistat-channels-1-size_y",
            "roistat-channels-1-use",
            "roistat-channels-2-min_x",
            "roistat-channels-2-min_y",
            "roistat-channels-2-name_",
            "roistat-channels-2-size_x",
            "roistat-channels-2-size_y",
            "roistat-channels-2-use",
            "roistat-channels-3-min_x",
            "roistat-channels-3-min_y",
            "roistat-channels-3-name_",
            "roistat-channels-3-size_x",
            "roistat-channels-3-size_y",
            "roistat-channels-3-use",
            "roistat-nd_array_port",
            "roistat-enable_callbacks",
        ],
    )

    # We call mv instead of prepare because prepare cannot technically be used
    # outside of a run.
    # See: https://github.com/DiamondLightSource/blueapi/issues/1211
    yield from bps.mv(
        *(spectroscopy_detector.driver.acquire_time, exposure_time),
        *(
            spectroscopy_detector.driver.acquire_period,
            exposure_time + MANTA_ACQUIRE_PERIOD_PAD,
        ),
        group="spectroscopy_detector_aquire",
    )

    params: list[NDAttributeParam] = []
    for channel in list(spectroscopy_detector.roistat.channels.keys()):  # type: ignore
        roistatn = spectroscopy_detector.roistat.channels[channel]  # type: ignore
        assert isinstance(roistatn, NDROIStatNIO)

        channel_name = yield from bps.rd(roistatn.name_)

        params.append(
            NDAttributeParam(
                name=f"{channel_name}Total",
                param="ROISTAT_TOTAL",
                datatype=NDAttributeDataType.DOUBLE,
                addr=channel - 1,
                description=f"Sum of {channel_name} channel",
            )
        )

    yield from setup_ndattributes(spectroscopy_detector.roistat, params)  # type: ignore

    yield from load_settings(
        device=sample_stage,
        design_name="sample_stage_baseline",
        whitelist_pvs=[
            "x-acceleration_time",
            "x-velocity",
            "y-acceleration_time",
            "y-velocity",
        ],
    )

    spec = spec or Line(sample_stage.x, 0, 5, 5)  # type: ignore

    # write json-serializable form of spec into metadata
    if metadata is None:
        metadata = {}
    metadata.update(spec_metadata(spec))
    # What to show of the run: the camera's colour totals. A step scan records the
    # stage's readbacks under the motors' own names; a fly scan's only position
    # readbacks are the PandA encoders, whose frame is not the spec's.
    metadata.setdefault(
        "reshape",
        reshape_hints(
            spec,
            [param.name for param in params],
            readbacks_in_spec_frame=scan_type == ScanType.STEP,
        ),
    )

    if scan_type == ScanType.FLY:
        LOGGER.info("Performing a fly scan.")
        # Captures the diodes alongside the camera
        yield from load_panda_settings(
            panda=pandabox,
            design_name="pandabox_baseline",
            whitelist_pvs=PANDABOX_WHITELIST,
        )
        yield from fly_scan(
            spec,
            spectroscopy_detector,
            pmac=pmac,
            pandabrick=pandabrick,
            exposure_time=exposure_time,
            detector_deadtime=MANTA_DETECTOR_DEADTIME,
            pandabrick_whitelist=PANDA_WHITELIST,
            metadata=metadata,
            pandabox=pandabox,
            diodes=spectroscopy_diodes,
        )
    elif scan_type == ScanType.STEP:
        LOGGER.info("Performing a step scan.")
        yield from spec_scan(
            {spectroscopy_detector, spectroscopy_diodes, sample_stage},
            spec,  # type: ignore
            metadata=metadata,
        )


def demo_spectroscopy(
    spectroscopy_detector: AravisDetector = spectroscopy_detector,
    sample_stage: XYZStage = sample_stage,
    pmac: PmacIO = pmac,
    pandabrick: HDFPanda = pandabrick,
    pandabox: HDFPanda = pandabox,
    spectroscopy_diodes: RGBDiodes = spectroscopy_diodes,
    total_number_of_scan_points: int = 25,
    grid_size: float = 5.0,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    exposure_time: float = 0.1,
    metadata: dict[str, Any] | None = None,
    *,
    scan_type: ScanType,
) -> MsgGenerator[None]:
    """Spectroscopy plan intended for use in Visr demonstrations to visitors.
    Scans a square grid. The time taken to scan is approximately linear in
    total_number_of_scan_points. All other parameters can be left at their defaults.
    """
    xsteps = ysteps = int(round(math.sqrt(max(total_number_of_scan_points, 1))))
    xmin = grid_origin_x
    xmax = grid_origin_x + grid_size
    ymin = grid_origin_y
    ymax = grid_origin_y + grid_size

    if scan_type == ScanType.FLY:
        velocity = grid_size / (xsteps * exposure_time)
        LOGGER.info("Estimated fly scan velocity is %.2f mm/s.", velocity)

        if velocity > MAX_STAGE_VELOCITY:
            raise ValueError(
                f"Requested fly scan requires {velocity:.2f} mm/s, "
                f"exceeding the maximum stage velocity of "
                f"{MAX_STAGE_VELOCITY:.2f} mm/s."
            )

    # Move to the start point
    # pmac should handle premove
    yield from bps.mv(
        *(sample_stage.x, xmin), *(sample_stage.y, ymin), group="initial_move"
    )

    grid = Line(sample_stage.y, ymin, ymax, ysteps) * ~Line(  # type: ignore
        sample_stage.x,  # type: ignore
        xmin,
        xmax,
        xsteps,
    )
    yield from spectroscopy(
        spectroscopy_detector=spectroscopy_detector,
        sample_stage=sample_stage,
        pmac=pmac,
        pandabrick=pandabrick,
        pandabox=pandabox,
        spectroscopy_diodes=spectroscopy_diodes,
        spec=grid,
        exposure_time=exposure_time,
        metadata=metadata,
        scan_type=scan_type,
    )
