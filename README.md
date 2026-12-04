# Ultra-AV vehicle role correction

In the [Ultra-AV](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV) dataset, the released extraction code assigns vehicle roles in the Argoverse 2 and Waymo Motion subsets differently from the dataset description. This repository provides a role label for every released trajectory in these two subsets and a script that applies the correction to the released step3 tables. No trajectory data are redistributed.

Pair types are written follower first: AV-HV means an automated vehicle following a human-driven vehicle.

## Summary

- **Argoverse 2.** The code writes the automated vehicle into the leader channel (`LV`), whereas the dataset description lists it as the following automated vehicle (`FAV`). Trajectories whose channels are in the right order are therefore HV-AV, not AV-HV.
- **Argoverse 2 and Waymo Motion.** In part of the trajectories the leader and follower channels are interchanged: the vehicle in the leader channel is physically behind the one in the follower channel.
- **Other sources.** None of the other twelve released tables, including Waymo Perception, shows interchanged channels ([sign check](roles/other_sources_sign_check.csv)).

| Source | Class | Corrected type | Action | Trajectories |
| --- | --- | --- | --- | ---: |
| Argoverse 2 | consistent | HV-AV | keep | 7,257 |
| Argoverse 2 | interchanged | AV-HV | swap | 2,033 |
| Argoverse 2 | undetermined | excluded | exclude | 703 |
| Waymo Motion | consistent | AV-HV | keep | 5,363 |
| Waymo Motion | interchanged | HV-AV | swap | 3,326 |
| Waymo Motion | undetermined | excluded | exclude | 179 |

## Quick start

Download and extract the step3 tables from [Ultra-AV on Figshare](https://figshare.com/articles/dataset/Ultra-AV_A_unified_longitudinal_trajectory_dataset_for_automated_vehicle/26339512), keeping their source folders. Python 3.9 or later with NumPy and pandas is required.

```sh
python -m pip install numpy pandas
python correct_ultraav.py roles   --data ultra-av --out my-roles
python correct_ultraav.py correct --data ultra-av --out corrected-ultra-av
```

- `roles` reproduces the role tables in [`roles/`](roles/).
- `correct` writes the step3 tables in the same folder structure. Interchanged trajectories are swapped and undetermined ones are dropped; add `--keep-undetermined` to keep them, with blank types and an extra `role_class` column.

On a single CPU thread, `roles` takes about 30 s and `correct` about 1 min for the full release.

## What the extraction code does

All links point to commit [`c46f3e0`](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/tree/c46f3e05cbae8358ccb0464d6632e1b7f3961062).

1. **AV channel.** The Argoverse 2 branch writes track `AV` to the leader channel ([code](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L408-L418)); the Waymo Motion branch writes the ego vehicle to the follower channel ([code](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L203-L216)). The [dataset schema](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/README.md#L68-L83) describes the follower as the automated vehicle.
2. **Partner selection.** Both branches pick the nearest vehicle on the positive side of a straight line fitted to the AV's path. The line's direction always has a positive x component and is not oriented by the direction of travel, so the selected vehicle is ahead of the AV when traffic moves along that direction and behind it when traffic moves against it. Combined with item 1, the channels are interchanged in Argoverse 2 when traffic moves along the fitted direction, and in Waymo Motion when it moves against it ([Argoverse 2 axis](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L325-L339) and [selection](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L377-L397); [Waymo axis](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L113-L126) and [selection](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L166-L189)).
3. **Why it is not visible in the released data.** Headway is an unsigned centre distance, and positions are rebuilt from follower speed and headway ([Argoverse 2](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/data_transformation.py#L645-L658), [Waymo](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/data_transformation.py#L604-L617)), so the position columns cannot show which vehicle is ahead. The consistency filter divides by a signed speed-difference integral, so every trajectory with a negative integral passes it ([Argoverse 2](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L429-L447), [Waymo](https://github.com/CATS-Lab/Filed-Experiment-Data-ULTra-AV/blob/c46f3e05cbae8358ccb0464d6632e1b7f3961062/Code/CF_extraction.py#L221-L240)).

## How roles are determined

When the channels are in the right order, the change in gap equals the integral of the speed difference (leader minus follower); when they are interchanged, the two have opposite signs. For each trajectory the script fits gap change against this integral through the origin and classifies it as follows.

- **Interchanged:** slope ≤ −0.8 with R² ≥ 0.8, and the swapped trajectory passes the consistency test: slope in [0.8, 1.2] with R² ≥ 0.8, or residual RMSE at most the 95th percentile of the consistent trajectories (0.968 m for Argoverse 2, 0.319 m for Waymo). The channels are swapped.
- **Undetermined:** too little excitation (integral range below 1 m), a jump (single-step residual above 2 m), or a failed swap. For Argoverse 2, whose type changes, a trajectory also needs a positive slope with R² ≥ 0.8 to be kept; the others are undetermined. Undetermined trajectories are excluded.
- **Consistent:** all remaining trajectories. Their channels are kept; most have a slope in [0.8, 1.2].

Each role table lists the statistics behind its label in the `stat_` columns, keyed by `Trajectory_ID` within each release file. The released files do not keep the original scenario and track IDs, so the labels rest on the released signals and the extraction code.

## Check on raw Argoverse 2 data

To test the code reading and the classification against ground truth, we ran the released extraction, transformation and cleaning code on 6,408 public Argoverse 2 motion-forecasting validation scenarios and took vehicle order from the raw positions ([script](validation/check_raw_av2.py), [pairs](validation/raw_av2_check_pairs.csv), [summary](validation/raw_av2_check_summary.csv)).

- The AV was in the leader channel in all 387 extracted pairs.
- Of the 300 pairs that passed Ultra-AV's filters, the channels were interchanged in 59 of the 60 pairs in which traffic moved along the fitted direction and in none of the 240 pairs in which it moved against it.
- The classification agreed with the raw vehicle order for every pair it classified: 284 of 300 after the filters (16 undetermined) and 365 of 387 before them (22 undetermined). No pair was misclassified.

Raw Waymo Motion data were not checked; the Waymo labels rest on the extraction code and the released data.

## Corrected tables

For swapped trajectories, `correct` exchanges `ID_FAV`/`ID_LV`, `Speed_FAV`/`Speed_LV` and `Acc_FAV`/`Acc_LV`, rebuilds `Pos_FAV` by trapezoidal integration of the new follower speed (0.1 s, starting from zero), sets `Pos_LV = Pos_FAV + Spatial_Headway`, and recomputes `Speed_Diff`. Time, `Spatial_Headway` and `Spatial_Gap` are unchanged. The two corrected tables add a `Type_FAV` column next to `Type_LV` (1 = AV, 0 = HV), because the follower is no longer always the AV.

## Citation and license

If you use this correction, please cite the Ultra-AV dataset:

> Zhou, H., Ma, K., Liang, S., Li, X., Qu, X., 2024. A unified longitudinal trajectory dataset for automated vehicle. *Scientific Data* 11, 1123. https://doi.org/10.1038/s41597-024-03795-y

and the study for which the correction was made: [paper to be added].

The Ultra-AV authors have been informed of this correction.

The code is released under the [MIT license](LICENSE). The role tables are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
