"""Cover platform for the Garage Door Vision integration."""

from __future__ import annotations

from typing import Any

from homeassistant.components.button import DOMAIN as BUTTON_DOMAIN, SERVICE_PRESS
from homeassistant.components.cover import (
    CoverDeviceClass,
    CoverEntity,
    CoverEntityFeature,
)
from homeassistant.const import ATTR_ENTITY_ID
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import CONF_BUTTON, DOMAIN, PlannerState
from .coordinator import GarageDoorVisionConfigEntry, GarageDoorVisionCoordinator

# Never send two presses at once: the button toggles the door
PARALLEL_UPDATES = 1


async def async_setup_entry(
    hass: HomeAssistant,
    entry: GarageDoorVisionConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the garage door cover."""
    async_add_entities([GarageDoorCover(entry.runtime_data, entry)])


class GarageDoorCover(CoordinatorEntity[GarageDoorVisionCoordinator], CoverEntity):
    """Garage door operated by a button and observed by a camera."""

    _attr_device_class = CoverDeviceClass.GATE
    _attr_supported_features = CoverEntityFeature.OPEN | CoverEntityFeature.CLOSE
    _attr_has_entity_name = True
    _attr_name = None

    def __init__(
        self,
        coordinator: GarageDoorVisionCoordinator,
        entry: GarageDoorVisionConfigEntry,
    ) -> None:
        """Initialize the cover."""
        super().__init__(coordinator)
        self._button_entity: str = entry.data[CONF_BUTTON]
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="Garage Door",
            entry_type=DeviceEntryType.SERVICE,
        )

    @property
    def _planner_state(self) -> PlannerState:
        return self.coordinator.garage_planner.state

    @property
    def is_closed(self) -> bool | None:
        """Return if the door is closed, or None if that is not known."""
        if self._planner_state is PlannerState.UNKNOWN:
            return None
        return self._planner_state is PlannerState.CLOSE

    @property
    def is_opening(self) -> bool:
        """Return if the door is opening."""
        return self._planner_state is PlannerState.OPENING

    @property
    def is_closing(self) -> bool:
        """Return if the door is closing."""
        return self._planner_state is PlannerState.CLOSING

    async def _press_button(self) -> None:
        await self.hass.services.async_call(
            BUTTON_DOMAIN,
            SERVICE_PRESS,
            {ATTR_ENTITY_ID: self._button_entity},
            blocking=True,
            context=self._context,
        )

    async def async_open_cover(self, **kwargs: Any) -> None:
        """Open the door."""
        # The button toggles, so pressing it now would close or stop the door
        if self._planner_state in (PlannerState.OPEN, PlannerState.OPENING):
            return
        await self._press_button()
        self.coordinator.garage_planner.open_cover()
        self.async_write_ha_state()

    async def async_close_cover(self, **kwargs: Any) -> None:
        """Close the door."""
        # The button toggles, so pressing it now would open or stop the door
        if self._planner_state in (PlannerState.CLOSE, PlannerState.CLOSING):
            return
        await self._press_button()
        self.coordinator.garage_planner.close_cover()
        self.async_write_ha_state()
