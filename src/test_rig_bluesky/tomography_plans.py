"""Bluesky plans for tomography experiments."""

import asyncio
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
from dodal.devices.beamlines.b01_1.flip_mirror import FlipMirror
from dodal.devices.motors import XThetaStage
from dodal.plans import spec_scan
from ophyd_async.core import AsyncStatus, DetectorTrigger, Device, Reference, StrictEnum
from ophyd_async.epics.adaravis import AravisDetector
from ophyd_async.epics.pmac import PmacIO
from ophyd_async.fastcs.panda import HDFPanda
from pydantic import Field
from scanspec.specs import Line, Spec

from .plans import ScanType, fly_scan, load_settings, pandabrick, pmac, serialize_spec

LOGGER = logging.getLogger(__name__)


# ======================================================================================
# MOVING TO DODAL
# ======================================================================================


class ImageType(StrictEnum):
    """Type of images, so the reconstruction workflow can tell them apart."""

    DARK = "dark"
    FLAT = "flat"
    PROJECTION = "projection"


class TomographyState(Device, Movable[ImageType]):
    """Moves the rig into the configuration for taking each type of image.

    Darks: sample out, tomography flip mirror out.
    Flats: sample out, tomography flip mirror in.
    Projections: sample in, tomography flip mirror in.
    The spectroscopy flip mirror is always out.

    The sample's "in" and "out" positions are given by the caller, as stage x
    positions in mm.
    """

    def __init__(
        self,
        stage: XThetaStage,
        tomography_flip_mirror: FlipMirror,
        spectroscopy_flip_mirror: FlipMirror,
        sample_in_h: float,
        sample_out_h: float,
        name: str = "",
    ):
        self._sample_in_h = sample_in_h
        self._sample_out_h = sample_out_h

        self._stage = Reference(stage)
        self._tomography_flip_mirror = Reference(tomography_flip_mirror)
        self._spectroscopy_flip_mirror = Reference(spectroscopy_flip_mirror)
        super().__init__(name=name)

    @AsyncStatus.wrap
    async def set(self, image_type: ImageType) -> None:

        match image_type:
            case ImageType.DARK:
                sample_h = self._sample_out_h
                light_on = False

            case ImageType.FLAT:
                sample_h = self._sample_out_h
                light_on = True

            case ImageType.PROJECTION:
                sample_h = self._sample_in_h
                light_on = True

            case _:
                raise ValueError(f"Unknown image type: {image_type!r}")

        await asyncio.gather(
            self._stage().x.set(sample_h),
            self._tomography_flip_mirror().set(light_on),
            self._spectroscopy_flip_mirror().set(False),
        )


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
# Shared by the darks, flats and projections runs of one tomography scan
GROUP_KEY = "tomography_group"
# Recorded on the projections run, pointing at the calibration runs taken before
# it
DARKS_UID_KEY = "darks_uid"
FLATS_UID_KEY = "flats_uid"
# Name the data keys holding the images and, on the projections run, the
# rotation angles, so consumers such as Tiled need not guess them: they differ
# between scan types (a fly scan records the angle from the PandA's encoder, a
# step scan from the stage's motor)
IMAGE_DATA_KEY = "image_data_key"
ROTATION_ANGLE_KEY = "rotation_angle_key"

# Acquires the projections as one run, given the metadata to put on it
AcquireProjections = Callable[[dict[str, Any]], MsgGenerator[None]]


def _tomography(
    detector: Readable,
    state: Movable[ImageType],
    acquire_projections: AcquireProjections | None = None,
    *,
    num_darks: int | None = None,
    num_flats: int | None = None,
    order: Sequence[ImageType] = (ImageType.DARK, ImageType.FLAT, ImageType.PROJECTION),
    metadata: dict[str, Any] | None = None,
) -> MsgGenerator[None]:
    """Take each image type in order, as separate runs sharing a group key.

    Args:
        detector: Read for the darks and flats.
        state: Moved to each image type before its images are taken.
        acquire_projections: Called once the state is at PROJECTION, with the
            metadata for the projections run. None skips projections entirely,
            including the state move.
        num_darks: Number of darks. None skips darks entirely, including the
            state move.
        num_flats: Number of flats. None skips flats entirely, including the
            state move.
        order: The order to take the image types in. It also filters them: an
            image type left out of order is not taken.
        metadata: Added to every run. IMAGE_TYPE_KEY, IMAGE_KEY, GROUP_KEY and
            IMAGE_DATA_KEY (the detector's name) are set by this plan and replace
            any value given for them here, as do DARKS_UID_KEY and FLATS_UID_KEY
            on the projections run when those images are taken.
    """
    _validate(acquire_projections, num_darks, num_flats, order)

    shared_metadata = {
        **(metadata or {}),
        GROUP_KEY: str(uuid4()),
        IMAGE_DATA_KEY: detector.name,
    }
    calibration = {
        ImageType.DARK: (num_darks, DARKS_UID_KEY),
        ImageType.FLAT: (num_flats, FLATS_UID_KEY),
    }
    calibration_uids: dict[str, str] = {}

    for image_type in order:
        match image_type:
            case ImageType.PROJECTION:
                if acquire_projections is None:
                    continue
                yield from _move_to(state, image_type)
                yield from acquire_projections(
                    {
                        **shared_metadata,
                        **_image_metadata(image_type),
                        **calibration_uids,
                    }
                )

            case ImageType.DARK | ImageType.FLAT:
                num_images, uid_key = calibration[image_type]
                if num_images is None:
                    continue
                LOGGER.info("Collecting %d %s images.", num_images, image_type.value)
                yield from _move_to(state, image_type)
                calibration_uids[uid_key] = yield from count(
                    [detector],
                    num=num_images,
                    md={**shared_metadata, **_image_metadata(image_type)},
                )


def _validate(
    acquire_projections: AcquireProjections | None,
    num_darks: int | None,
    num_flats: int | None,
    order: Sequence[ImageType],
) -> None:
    """Raise ValueError if _tomography's arguments do not describe a valid scan."""
    for name, num in (("num_darks", num_darks), ("num_flats", num_flats)):
        if num is not None and num < 1:
            raise ValueError(f"{name} must be at least 1, or None to skip; got {num}")
    if len(set(order)) != len(order):
        raise ValueError(f"order must not repeat an image type; got {order}")
    collected = {
        ImageType.DARK: num_darks is not None,
        ImageType.FLAT: num_flats is not None,
        ImageType.PROJECTION: acquire_projections is not None,
    }
    if not any(collected[image_type] for image_type in order):
        raise ValueError(
            "Nothing to collect: give num_darks, num_flats or acquire_projections "
            f"for at least one image type in order {order}"
        )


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
tomography_flip_mirror = inject("tomography_flip_mirror")
spectroscopy_flip_mirror = inject("spectroscopy_flip_mirror")

# Tomography stage x positions, in mm
SAMPLE_OUT_H = 35.0
SAMPLE_IN_H = -9.0

# The pandabrick dataset the rotation encoder is captured into in a fly scan,
# as named in pandabrick_baseline.yaml (incenc.8.val_dataset)
PANDA_THETA_DATASET = "THETA"

# The Alvium's trigger input is the Line0 GPIO
DETECTOR_TRIGGER_SOURCE = "Line0"

START_ANGLE = 0.0  # degrees
ANGULAR_RANGE = 360.0  # degrees
NUM_DARKS: int | None = None  # None takes no darks
NUM_FLATS: int | None = None  # None takes no flats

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

# TODO: conservative estimates for now
ALVIUM_ACQUIRE_PERIOD_PAD = 25e-3
ALVIUM_DETECTOR_DEADTIME = 25e-3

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


def _wind_back(stage: XThetaStage, start_angle: float) -> MsgGenerator[None]:
    # unwind to leave the stage where the next scan expects it.
    # currently this winds back the full rotation but should look
    # into changing it so that we just advance one step to the
    # beginning again and reset the angle to 0?
    yield from bps.mv(stage.theta, start_angle, group="wind_back")


def demo_tomography(
    detector: AravisDetector = tomography_detector,
    stage: XThetaStage = tomography_stage,
    tomography_flip_mirror: FlipMirror = tomography_flip_mirror,
    spectroscopy_flip_mirror: FlipMirror = spectroscopy_flip_mirror,
    pmac: PmacIO = pmac,
    pandabrick: HDFPanda = pandabrick,
    number_of_projections: NumProjections = 360,
    exposure_time: float = 0.1,
    metadata: dict[str, Any] | None = None,
    *,
    scan_type: ScanType,
) -> MsgGenerator[None]:
    """Tomography scan for ViSR demonstrations to visitors.

    Takes any darks and flats, then rotates the sample through a full turn taking
    number_of_projections evenly spaced projections. Afterwards the rotation stage
    is wound back to its start angle, whether the scan succeeded or failed.

    Args:
        number_of_projections: Number of projections over the full turn, from 30
            to 1440.
        exposure_time: Time per projection, in seconds. In a fly scan this is the
            time per frame, and the detector exposes for it minus the detector
            deadtime; darks and flats are exposed for the same time as the
            projections.
        metadata: Added to every run.
        scan_type: FLY rotates continuously, triggering the detector as it goes.
            STEP stops at each angle to take each projection.
    """
    # ---- build the rig's state -----------------------------------------------
    state = TomographyState(
        stage,
        tomography_flip_mirror,
        spectroscopy_flip_mirror,
        sample_in_h=SAMPLE_IN_H,
        sample_out_h=SAMPLE_OUT_H,
        name="tomography_state",
    )

    # ---- set up detector and stage -------------------------------------------
    detector_exposure = (
        exposure_time - ALVIUM_DETECTOR_DEADTIME
        if scan_type == ScanType.FLY
        else exposure_time
    )
    yield from _setup_detector(detector, detector_exposure)
    yield from load_settings(
        device=stage,
        design_name="tomography_stage_baseline",
        whitelist_pvs=STAGE_WHITELIST,
    )

    # ---- define projections and move to start --------------------------------
    spec = _projection_spec(stage, number_of_projections, ANGULAR_RANGE, START_ANGLE)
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
            LOGGER.info("Performing a tomography fly scan.")
            yield from fly_scan(
                spec,
                detector,
                pmac=pmac,
                pandabrick=pandabrick,
                exposure_time=exposure_time,
                detector_deadtime=ALVIUM_DETECTOR_DEADTIME,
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
            detector,
            state,
            acquire_projections,
            num_darks=NUM_DARKS,
            num_flats=NUM_FLATS,
            metadata=metadata,
        ),
        _wind_back(stage, START_ANGLE),
    )
