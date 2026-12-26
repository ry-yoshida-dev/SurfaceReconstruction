# cleaning

## Overview

Removal of the parts of a mesh that the samples do not support.

## Components

| Component | Description |
|---|---|
| [sample_distance_trimmer.py](sample_distance_trimmer.py) | `SampleDistanceTrimmer`: removes faces farther from the samples than their spacing allows |
| [component_filter.py](component_filter.py) | `ComponentFilter`: removes small connected components |
