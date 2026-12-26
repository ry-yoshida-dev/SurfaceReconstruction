# color_adjusters

## Overview

Implementations of `ColorAdjuster`, one per `ColorAdjustment`.

## Components

| Component | Description |
|---|---|
| [global_leveling.py](global_leveling.py) | `GlobalLeveling`: smooth per-vertex offsets that match the views along the seams, with Huber weights |
| [no_adjustment.py](no_adjustment.py) | `NoAdjustment`: the colors of the views as they are |
