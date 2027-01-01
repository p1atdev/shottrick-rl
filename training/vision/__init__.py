"""Vision model training, synthetic data generation, evaluation, and ONNX export for PGST."""

# Mirrors `assist_vision.cards.ACTIVE_TRICK_NAMES` so GPU training environments do not need `shottrick` Rust ext.
CARD_CLASS_NAMES: tuple[str, ...] = (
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
DEFAULT_INPUT_HW: tuple[int, int] = (192, 640)
