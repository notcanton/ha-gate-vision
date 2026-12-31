"""Read still images from a Home Assistant camera entity."""

from __future__ import annotations

from homeassistant.components.camera import async_get_image
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError

IMAGE_TIMEOUT = 10


async def get_camera_frame(hass: HomeAssistant, camera_entity_id: str) -> bytes:
    """Return the current camera frame as encoded image bytes (JPEG/PNG).

    Raises HomeAssistantError if the camera cannot provide an image.
    """
    state = hass.states.get(camera_entity_id)
    if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
        raise HomeAssistantError(f"Camera {camera_entity_id} is not ready")

    image = await async_get_image(hass, camera_entity_id, timeout=IMAGE_TIMEOUT)
    return image.content
