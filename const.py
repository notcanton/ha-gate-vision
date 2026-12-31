"""Constants for the Garage Door Vision integration."""

from datetime import timedelta
from enum import Enum

DOMAIN = "garage_door_vision"

CONF_BUTTON = "button_entity"
CONF_CAMERA = "camera_entity"
CONF_TRACKER_URL = "tracker_url"

SCAN_INTERVAL = timedelta(seconds=1)

STORAGE_VERSION = 1
STORAGE_KEY = "garage_door_vision_calibration"


class PlannerState(Enum):
    """State of the garage door as tracked by the planner."""

    OPEN = 1
    CLOSE = 2
    OPENING = 3
    CLOSING = 4
    UNKNOWN = 5
