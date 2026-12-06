"""Nominal conversion between raw tape motion and averaging-pulley inputs."""

DEFAULT_CHEST_FRACTION = 0.25
CHEST_FRACTIONS = (DEFAULT_CHEST_FRACTION, 0.5)


def stage_gains(ratio, chest_fraction):
    if ratio not in (2, 3, 4) or chest_fraction not in CHEST_FRACTIONS:
        raise ValueError(
            "Choose a capstan ratio of 2, 3 or 4 and chest fraction 0.25 or 0.5"
        )
    return 2 * chest_fraction / ratio, 2 * (1 - chest_fraction) / ratio
