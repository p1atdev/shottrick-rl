"""Vision model training, synthetic data generation, evaluation, and ONNX export for PGST."""

# Mirrors `assist_vision.cards.CARD_DETECTOR_NAMES` so GPU training environments do not need `shottrick` Rust ext.
ACTIVE_TRICK_CLASS_NAMES: tuple[str, ...] = (
    "Check",
    "TwoHand",
    "CoolOff",
    "Blessing",
    "BellOfConfusion",
    "Breakthrough",
    "Doping",
    "HeavenHell",
    "PukeyKiss",
    "ResettingShot",
)
PASSIVE_CARD_CLASS_NAMES: tuple[str, ...] = (
    "DevilLiver",
    "BadBuzz",
)
CARD_CLASS_NAMES: tuple[str, ...] = ACTIVE_TRICK_CLASS_NAMES + PASSIVE_CARD_CLASS_NAMES
DEFAULT_INPUT_HW: tuple[int, int] = (192, 640)
