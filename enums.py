from enum import Enum

class ContextManageStrategy(Enum):
    SLIDING_WINDOW = "SLIDING_WINDOW"
    SUMMARIZING = "SUMMARIZING"