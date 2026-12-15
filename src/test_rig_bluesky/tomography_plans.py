"""Bluesky plans for tomography experiments."""

import logging
from collections.abc import Callable, Sequence
from typing import Annotated, Any
from uuid import uuid4

import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
from bluesky.plans import count
from bluesky.protocols import Movable, Readable
from bluesky.utils import MsgGenerator
from dodal.common import inject
from dodal.common.enums import ImageType
from dodal.devices.beamlines.b01_1.tomography_state import TomographyState
from dodal.devices.motors import XThetaStage
from dodal.plans import spec_scan
from ophyd_async.core import DetectorTrigger
from ophyd_async.epics.adaravis import AravisDetector
from ophyd_async.epics.pmac import PmacIO
from ophyd_async.fastcs.panda import HDFPanda
from pydantic import Field
from scanspec.specs import Line, Spec

from .plans import ScanType, fly_scan, load_settings, pandabrick, pmac, serialize_spec

LOGGER = logging.getLogger(__name__)


# ======================================================================================
# GENERIC LIBRARY FILES
# ======================================================================================

# Metadata key holding the run's ImageType, as its readable string value
IMAGE_TYPE_KEY = "image_type"
# Metadata key holding the run's NeXus NXtomo image_key, the integer that
# tomography reconstruction software uses to tell the image types apart
IMAGE_KEY = "image_key"
NXTOMO_IMAGE_KEYS: dict[ImageType, int] = {
    ImageType.PROJECTION: 0,
    ImageType.FLAT: 1,
    ImageType.DARK: 2,
}
# Shared by all the runs of one tomography scan
GROUP_KEY = "tomography_group"
# The run's position in its group, from 0, and the number of runs in the group,
# so consumers such as Tiled can order the runs and tell when a scan is complete
GROUP_INDEX_KEY = "tomography_group_index"
GROUP_SIZE_KEY = "tomography_group_size"
# Name the data keys holding the images and, on projections runs, the rotation
# angles, so consumers such as Tiled need not guess them: they differ between
# scan types (a fly scan records the angle from the PandA's encoder, a step scan
# from the stage's motor)
IMAGE_DATA_KEY = "image_data_key"
ROTATION_ANGLE_KEY = "rotation_angle_key"

# Acquires one run, given the metadata to put on it
Acquire = Callable[[dict[str, Any]], MsgGenerator[Any]]
# An image type, and how to acquire a run of it
Acquisition = tuple[ImageType, Acquire]


def darks(detectors: Sequence[Readable], num: int) -> Acquisition:
    """A run of num darks, taken with count."""
    return ImageType.DARK, _counted(detectors, num)


def flats(detectors: Sequence[Readable], num: int) -> Acquisition:
    """A run of num flats, taken with count."""
    return ImageType.FLAT, _counted(detectors, num)


def projections(acquire: Acquire) -> Acquisition:
    """A run of projections, acquired by the given callable."""
    return ImageType.PROJECTION, acquire


def _tomography(
    state: Movable[ImageType],
    acquisitions: Sequence[Acquisition],
    *,
    image_data_key: str,
    metadata: dict[str, Any] | None = None,
) -> MsgGenerator[None]:
    """Take each acquisition in order, as separate runs sharing a group key.

    Args:
        state: Moved to each acquisition's image type before it is acquired.
        acquisitions: The runs to take, in order. Image types may come in any
            order and repeat, e.g. flats before and after the projections.
            Build them with darks, flats and projections, or as
            (ImageType, Acquire) pairs for custom acquisition.
        image_data_key: The data key holding the images, recorded on every run.
        metadata: Added to every run. IMAGE_TYPE_KEY, IMAGE_KEY, GROUP_KEY,
            GROUP_INDEX_KEY, GROUP_SIZE_KEY and IMAGE_DATA_KEY are set by this
            plan and replace any value given for them here.
    """
    if not acquisitions:
        raise ValueError("Nothing to collect: give at least one acquisition")

    shared_metadata = {
        **(metadata or {}),
        GROUP_KEY: str(uuid4()),
        GROUP_SIZE_KEY: len(acquisitions),
        IMAGE_DATA_KEY: image_data_key,
    }

    for index, (image_type, acquire) in enumerate(acquisitions):
        LOGGER.info(
            "Acquiring %s (%d of %d).", image_type.value, index + 1, len(acquisitions)
        )
        yield from _move_to(state, image_type)
        yield from acquire(
            {
                **shared_metadata,
                **_image_metadata(image_type),
                GROUP_INDEX_KEY: index,
            }
        )


def _counted(detectors: Sequence[Readable], num: int) -> Acquire:
    """Acquire a run of num software-triggered images from detectors."""
    if num < 1:
        raise ValueError(f"num must be at least 1; got {num}")

    def acquire(run_metadata: dict[str, Any]) -> MsgGenerator[str]:
        return (yield from count(list(detectors), num=num, md=run_metadata))

    return acquire


def _image_metadata(image_type: ImageType) -> dict[str, Any]:
    """The metadata that says which type of image a run holds."""
    return {
        IMAGE_TYPE_KEY: image_type.value,
        IMAGE_KEY: NXTOMO_IMAGE_KEYS[image_type],
    }


def _move_to(state: Movable[ImageType], image_type: ImageType) -> MsgGenerator[None]:
    yield from bps.mv(state, image_type, group=f"move_to_{image_type.value}")


# ======================================================================================
# ViSR tomography_plans.py
# ======================================================================================

tomography_detector = inject("tomography_detector")
tomography_stage = inject("tomography_stage")
tomography_state = inject("tomography_state")

# Tomography stage x positions, in mm
SAMPLE_IN_BEAM_H = -9.0
SAMPLE_OUT_OF_BEAM_H = 35.0
SAMPLE_OUT_OF_BATH_H = 85.0

# The pandabrick dataset the rotation encoder is captured into in a fly scan,
# as named in pandabrick_baseline.yaml (incenc.8.val_dataset)
PANDA_THETA_DATASET = "THETA"

# The Alvium's trigger input is the Line0 GPIO
DETECTOR_TRIGGER_SOURCE = "Line0"

START_ANGLE = 0.0  # degrees
ANGULAR_RANGE = 360.0  # degrees
NUM_DARKS: int = 3
NUM_FLATS: int = 3

MIN_PROJECTIONS = 30
MAX_PROJECTIONS = 1440

NumProjections = Annotated[
    int,
    Field(
        ge=MIN_PROJECTIONS,
        le=MAX_PROJECTIONS,
        description=("Number of projections over the angular range"),
    ),
]

MIN_EXPOSURE_TIME = 0.001  # seconds
MAX_EXPOSURE_TIME = 1.0  # seconds

ExposureTime = Annotated[
    float,
    Field(
        ge=MIN_EXPOSURE_TIME,
        le=MAX_EXPOSURE_TIME,
        description="Detector exposure per image, in seconds",
    ),
]

# TODO: conservative estimates for now
ALVIUM_ACQUIRE_PERIOD_PAD = 25e-3
ALVIUM_DETECTOR_DEADTIME = 25e-3

# A fly scan rotates at no more than this fraction of the rotation motor's
# max_velocity
THETA_VELOCITY_MARGIN = 0.9

DETECTOR_TRIGGER = DetectorTrigger.EXTERNAL_EDGE

DETECTOR_WHITELIST = [
    "hdf-nd_array_port",
    "hdf-enable_callbacks",
    "driver-acquire",
    "driver-trigger_mode",
    "driver-trigger_source",
]

STAGE_WHITELIST = [
    "theta-acceleration_time",
    "theta-velocity",
]

PANDA_WHITELIST = ["incenc-8-val_dataset"]


def _setup_detector(
    detector: AravisDetector, exposure_time: float
) -> MsgGenerator[None]:
    """Put the detector in its scanning state."""
    # ---- load baseline settings ----------------------------------------------
    yield from load_settings(
        device=detector,
        design_name="tomography_detector_baseline",
        whitelist_pvs=DETECTOR_WHITELIST,
    )

    # ---- set exposure --------------------------------------------------------
    # mv rather than prepare, because prepare cannot be used outside a run.
    # See: https://github.com/DiamondLightSource/blueapi/issues/1211
    yield from bps.mv(
        *(detector.driver.acquire_time, exposure_time),
        *(
            detector.driver.acquire_period,
            exposure_time + ALVIUM_ACQUIRE_PERIOD_PAD,
        ),
        group="detector_acquire",
    )


def _projection_spec(
    stage: XThetaStage,
    number_of_projections: int,
    angular_range: float,
    start_angle: float,
) -> Spec[Movable]:
    """number_of_projections evenly spaced over angular_range from start_angle."""
    angular_step = angular_range / number_of_projections
    last_angle = start_angle + angular_range - angular_step
    return Line(stage.theta, start_angle, last_angle, number_of_projections)  # type: ignore


def _fly_frame_period(
    exposure_time: float, angular_step: float, max_velocity: float
) -> float:
    """The time per projection in a fly scan, as short as the rig allows.

    Limited by the detector, which needs ALVIUM_DETECTOR_DEADTIME between
    exposures, and by the rotation motor, which must not exceed
    THETA_VELOCITY_MARGIN of its max_velocity.
    """
    if max_velocity <= 0:
        raise ValueError(
            f"The rotation motor's max_velocity must be positive; got {max_velocity}"
        )
    return max(
        exposure_time + ALVIUM_DETECTOR_DEADTIME,
        angular_step / (max_velocity * THETA_VELOCITY_MARGIN),
    )


def _wind_back(stage: XThetaStage, start_angle: float) -> MsgGenerator[None]:
    # unwind to leave the stage where the next scan expects it.
    # currently this winds back the full rotation but should look
    # into changing it so that we just advance one step to the
    # beginning again and reset the angle to 0?
    yield from bps.mv(stage.theta, start_angle, group="wind_back")


def demo_tomography(
    detector: AravisDetector = tomography_detector,
    stage: XThetaStage = tomography_stage,
    state: TomographyState = tomography_state,
    pmac: PmacIO = pmac,
    pandabrick: HDFPanda = pandabrick,
    number_of_projections: NumProjections = 360,
    exposure_time: ExposureTime = 0.1,
    metadata: dict[str, Any] | None = None,
    *,
    scan_type: ScanType,
) -> MsgGenerator[None]:
    """Tomography scan for ViSR demonstrations to visitors.

    Takes darks and flats, then rotates the sample through a full turn taking
    number_of_projections evenly spaced projections. Afterwards the rotation stage
    is wound back to its start angle, whether the scan succeeded or failed.

    Args:
        state: Moves the sample and flip mirrors into place for each image type.
            Its sample in/out positions are set to SAMPLE_IN_BEAM_H and
            SAMPLE_OUT_OF_BEAM_H.
        number_of_projections: Number of projections over the full turn, from 30
            to 1440.
        exposure_time: Detector exposure per image, in seconds, from 0.001 to 1.
            Darks and flats are exposed for the same time as the projections. A
            fly scan takes each projection as fast as the detector and the
            rotation motor allow, whatever the exposure, so a short exposure
            reduces motion blur rather than speeding the scan up beyond them.
        metadata: Added to every run.
        scan_type: FLY rotates continuously, triggering the detector as it goes.
            STEP stops at each angle to take each projection.
    """
    # ---- set the rig's sample positions --------------------------------------
    yield from bps.mv(
        *(state.sample_in_h, SAMPLE_IN_BEAM_H),
        *(state.sample_out_h, SAMPLE_OUT_OF_BEAM_H),
        group="sample_positions",
    )

    # ---- set up detector and stage -------------------------------------------
    yield from _setup_detector(detector, exposure_time)
    yield from load_settings(
        device=stage,
        design_name="tomography_stage_baseline",
        whitelist_pvs=STAGE_WHITELIST,
    )

    # ---- define projections and move to start --------------------------------
    spec = _projection_spec(stage, number_of_projections, ANGULAR_RANGE, START_ANGLE)
    frame_period: float | None = None
    if scan_type == ScanType.FLY:
        # Worked out before anything is acquired, so a bad max_velocity fails
        # before the darks and flats rather than after them
        max_velocity = yield from bps.rd(stage.theta.max_velocity)
        angular_step = ANGULAR_RANGE / number_of_projections
        frame_period = _fly_frame_period(exposure_time, angular_step, max_velocity)
        LOGGER.info(
            "Fly scan: %.4f s per projection, rotating at %.2f deg/s.",
            frame_period,
            angular_step / frame_period,
        )
    yield from bps.mv(stage.theta, START_ANGLE, group="initial_move")

    # ---- define how projections are acquired ---------------------------------
    def acquire_projections(run_metadata: dict[str, Any]) -> MsgGenerator[None]:
        """Acquire projections over spec, by fly or step scan."""
        run_metadata = {
            **run_metadata,
            "spec": serialize_spec(spec),
            ROTATION_ANGLE_KEY: (
                PANDA_THETA_DATASET if scan_type == ScanType.FLY else stage.theta.name
            ),
        }

        if scan_type == ScanType.FLY:
            assert frame_period is not None  # worked out above for fly scans
            LOGGER.info("Performing a tomography fly scan.")
            yield from fly_scan(
                spec,
                detector,
                pmac=pmac,
                pandabrick=pandabrick,
                # fly_scan exposes for exposure_time - detector_deadtime, so
                # passing the frame period and the gap between exposures gives
                # the requested exposure
                exposure_time=frame_period,
                detector_deadtime=frame_period - exposure_time,
                detector_trigger=DETECTOR_TRIGGER,
                detector_trigger_source=DETECTOR_TRIGGER_SOURCE,
                pandabrick_whitelist=PANDA_WHITELIST,
                plan_name="tomography_fly_scan",
                metadata=run_metadata,
            )
        elif scan_type == ScanType.STEP:
            LOGGER.info("Performing a tomography step scan.")
            yield from spec_scan(
                {detector, stage},
                spec,  # type: ignore
                metadata=run_metadata,
            )
        else:
            raise ValueError(f"Unsupported scan type: {scan_type}")

    # ---- run tomography, then wind back --------------------------------------
    yield from bpp.finalize_wrapper(
        _tomography(
            state,
            [
                darks([detector], NUM_DARKS),
                flats([detector], NUM_FLATS),
                projections(acquire_projections),
            ],
            image_data_key=detector.name,
            metadata=metadata,
        ),
        _wind_back(stage, START_ANGLE),
    )


def move_in_bath(stage: XThetaStage = tomography_stage) -> MsgGenerator[None]:
    """Lower the sample into the liquid bath, out of the beam."""
    yield from bps.mv(stage.x, SAMPLE_OUT_OF_BEAM_H, group="move_in_bath")


def move_out_bath(stage: XThetaStage = tomography_stage) -> MsgGenerator[None]:
    """Lift the sample out of the liquid bath."""
    yield from bps.mv(stage.x, SAMPLE_OUT_OF_BATH_H, group="move_out_bath")
