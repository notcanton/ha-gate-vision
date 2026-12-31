"""Config flow for the Garage Door Vision integration."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.components.button import DOMAIN as BUTTON_DOMAIN
from homeassistant.components.camera import DOMAIN as CAMERA_DOMAIN
from homeassistant.config_entries import (
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.core import callback
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.selector import (
    EntitySelector,
    EntitySelectorConfig,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
from homeassistant.helpers.update_coordinator import UpdateFailed

from .const import CONF_BUTTON, CONF_CAMERA, CONF_TRACKER_URL, DOMAIN
from .coordinator import GarageDoorVisionConfigEntry

USER_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_CAMERA): EntitySelector(
            EntitySelectorConfig(domain=CAMERA_DOMAIN)
        ),
        vol.Required(CONF_BUTTON): EntitySelector(
            EntitySelectorConfig(domain=BUTTON_DOMAIN)
        ),
        vol.Required(CONF_TRACKER_URL): TextSelector(
            TextSelectorConfig(type=TextSelectorType.URL)
        ),
    }
)


class GarageDoorVisionConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Garage Door Vision."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}

        if user_input is not None:
            # The calibration is stored per camera
            self._async_abort_entries_match({CONF_CAMERA: user_input[CONF_CAMERA]})
            try:
                cv.url(user_input[CONF_TRACKER_URL])
            except vol.Invalid:
                errors[CONF_TRACKER_URL] = "invalid_url"
            else:
                return self.async_create_entry(
                    title="Garage Door Vision", data=user_input
                )

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(USER_SCHEMA, user_input),
            errors=errors,
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: GarageDoorVisionConfigEntry,
    ) -> GarageDoorVisionOptionsFlow:
        """Create the options flow."""
        return GarageDoorVisionOptionsFlow()


class GarageDoorVisionOptionsFlow(OptionsFlow):
    """Handle calibration of the closed position."""

    config_entry: GarageDoorVisionConfigEntry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show the options menu."""
        return self.async_show_menu(step_id="init", menu_options=["calibrate"])

    async def async_step_calibrate(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Store the current door position as the closed position."""
        errors: dict[str, str] = {}

        if user_input is not None:
            # runtime_data only exists while the entry is loaded
            if self.config_entry.state is not ConfigEntryState.LOADED:
                return self.async_abort(reason="not_loaded")

            try:
                calibrated = await self.config_entry.runtime_data.async_calibrate()
            except UpdateFailed:
                errors["base"] = "cannot_connect"
            else:
                if calibrated:
                    return self.async_create_entry(data=self.config_entry.options)
                errors["base"] = "marker_not_found"

        return self.async_show_form(
            step_id="calibrate", data_schema=vol.Schema({}), errors=errors
        )
