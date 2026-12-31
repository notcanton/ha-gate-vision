"""Coordinator for the Garage Door Vision integration."""

from __future__ import annotations

import logging
import time
from typing import Any

import aiohttp
import numpy as np

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed

from .camera_reader import get_camera_frame
from .const import (
    CONF_CAMERA,
    CONF_TRACKER_URL,
    SCAN_INTERVAL,
    STORAGE_KEY,
    STORAGE_VERSION,
    PlannerState,
)

_LOGGER = logging.getLogger(__name__)

MARKER_ID = 1
TRACKER_TIMEOUT = aiohttp.ClientTimeout(total=10)

type GarageDoorVisionConfigEntry = ConfigEntry[GarageDoorVisionCoordinator]


class GarageDoorPlanner:
    """Derive the door state from button presses and marker positions."""

    THRESHOLD = 0.01
    TIMEOUT = 30
    MIN_TIME = 2

    def __init__(self) -> None:
        """Initialize an uncalibrated planner."""
        self.state = PlannerState.UNKNOWN
        self.close_pos: np.ndarray | None = None
        self.button_press_time = 0.0

    def setup(self, pos: np.ndarray, state: PlannerState) -> None:
        """Set the closed position, and the state the door is in now."""
        self.close_pos = pos
        self.state = state

    def open_cover(self) -> None:
        """Handle the button being pressed to open the door."""
        self._handle_button_pressed(PlannerState.OPENING)

    def close_cover(self) -> None:
        """Handle the button being pressed to close the door."""
        self._handle_button_pressed(PlannerState.CLOSING)

    def _handle_button_pressed(self, state: PlannerState) -> None:
        # Without calibration there is no way to tell when the door is done moving
        if self.close_pos is None:
            return
        self.button_press_time = time.monotonic()
        self.state = state

    def run(self, pos: np.ndarray | None) -> None:
        """Update the state from a marker position, or None if it was not seen."""
        if self.close_pos is None:
            return

        # Where the door is according to the camera. None if the marker was not
        # seen: either the door is moving, or the detection failed.
        seen: PlannerState | None = None
        if pos is not None:
            dist = float(np.linalg.norm(pos - self.close_pos))
            _LOGGER.debug("Distance from closed position: %s", dist)
            seen = PlannerState.CLOSE if dist < self.THRESHOLD else PlannerState.OPEN

        match self.state:
            case PlannerState.OPENING:
                self._run_moving(seen, PlannerState.OPEN)
            case PlannerState.CLOSING:
                self._run_moving(seen, PlannerState.CLOSE)
            case _:
                # TODO: a door moved by the remote reads as open while it is still
                # moving, there is no way of knowing right now
                if seen is not None:
                    self.state = seen

    def _run_moving(self, seen: PlannerState | None, target: PlannerState) -> None:
        elapsed = time.monotonic() - self.button_press_time
        if seen is target and elapsed > self.MIN_TIME:
            self.state = target
        elif elapsed > self.TIMEOUT:
            # Took too long. Trust the camera, or assume the move completed if the
            # marker is not visible.
            self.state = seen or target
            _LOGGER.debug("Forced state to %s due to timeout", self.state)


class GarageDoorVisionCoordinator(DataUpdateCoordinator[None]):
    """Poll the camera and track the position of the door."""

    config_entry: GarageDoorVisionConfigEntry

    def __init__(self, hass: HomeAssistant, entry: GarageDoorVisionConfigEntry) -> None:
        """Initialize the coordinator."""
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name="Garage Door Vision",
            update_interval=SCAN_INTERVAL,
        )

        self.camera_entity: str = entry.data[CONF_CAMERA]
        self.tracker_url: str = entry.data[CONF_TRACKER_URL]
        self.garage_planner = GarageDoorPlanner()
        self._session = async_get_clientsession(hass)
        self._store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"{STORAGE_KEY}_{self.camera_entity}"
        )

    async def _async_setup(self) -> None:
        """Load the calibration from storage."""
        if calibration_data := await self._store.async_load():
            _LOGGER.debug("Loaded calibration from storage")
            # The door may have moved since, so wait for the camera to see it
            self.garage_planner.setup(
                np.array(calibration_data["close_position"]), PlannerState.UNKNOWN
            )
        else:
            _LOGGER.debug("No existing calibration found")

    async def _async_get_garage_position(self) -> np.ndarray | None:
        """Return the corners of the marker, or None if it is not visible.

        Raises UpdateFailed if the camera or the tracker is not working.
        """
        try:
            frame = await get_camera_frame(self.hass, self.camera_entity)
        except Exception as err:  # noqa: BLE001 - depends on the camera integration
            raise UpdateFailed(f"Error getting camera image: {err}") from err

        form = aiohttp.FormData()
        form.add_field(
            "file", frame, filename="upload", content_type="application/octet-stream"
        )
        try:
            async with self._session.post(
                self.tracker_url,
                data=form,
                timeout=TRACKER_TIMEOUT,
                raise_for_status=True,
            ) as resp:
                pos_data = await resp.json(content_type=None)
        except (aiohttp.ClientError, TimeoutError, ValueError) as err:
            raise UpdateFailed(f"Error communicating with tracker: {err!r}") from err

        try:
            if pos_data["ids"] is None:
                return None
            # OpenCV returns the ids as a nested array, one row per marker
            ids = np.ravel(pos_data["ids"])
            for marker_id, corner in zip(ids, pos_data["corners"], strict=True):
                if marker_id == MARKER_ID:
                    return np.array(corner[0], dtype=float)
        except (IndexError, KeyError, TypeError, ValueError) as err:
            raise UpdateFailed(f"Unexpected response from tracker: {err!r}") from err
        return None

    async def _async_update_data(self) -> None:
        """Update the door state from the camera."""
        try:
            pos = await self._async_get_garage_position()
        except UpdateFailed:
            # Keep the open/close timeout running
            self.garage_planner.run(None)
            raise
        self.garage_planner.run(pos)

    async def async_calibrate(self) -> bool:
        """Store the current position as closed, return False if it is not visible.

        Raises UpdateFailed if the camera or the tracker is not working.
        """
        pos = await self._async_get_garage_position()
        if pos is None:
            _LOGGER.debug("Calibration failed: marker not found")
            return False

        await self._store.async_save({"close_position": pos.tolist()})
        self.garage_planner.setup(pos, PlannerState.CLOSE)
        self.async_update_listeners()
        _LOGGER.debug("Calibrated closed position: %s", pos)
        return True
