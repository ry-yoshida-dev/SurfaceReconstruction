# color_adjusters

## Overview

Implementations of `ColorAdjuster`, one per `ColorAdjustment`.

## Components

| Component | Description |
|---|---|
| [global_leveling.py](global_leveling.py) | `GlobalLevelingColorAdjuster`: smooth per-vertex offsets that match the views along the seams, with Huber weights |
| [identity.py](identity.py) | `IdentityColorAdjuster`: the colors of the views as they are |
