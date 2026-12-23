# ISPRS dataset splits

Each ID identifies an original aerial tile and its matching label before cropping.
For example, Vaihingen ID `1` corresponds to `top_mosaic_09cm_area1.tif`.
Potsdam IDs use row and column coordinates such as `2_10`.

| Dataset | Split | Tiles | Original tile IDs |
| --- | --- | ---: | --- |
| Vaihingen | Train | 15 | `1`, `3`, `5`, `7`, `11`, `13`, `15`, `17`, `21`, `23`, `26`, `28`, `32`, `34`, `37` |
| Vaihingen | Validation | 1 | `30` |
| Vaihingen | Test | 17 | `2`, `4`, `6`, `8`, `10`, `12`, `14`, `16`, `20`, `22`, `24`, `27`, `29`, `31`, `33`, `35`, `38` |
| Potsdam | Train | 22 | `2_11`, `2_12`, `3_10`, `3_11`, `3_12`, `4_10`, `4_11`, `4_12`, `5_10`, `5_11`, `5_12`, `6_7`, `6_8`, `6_9`, `6_10`, `6_11`, `6_12`, `7_7`, `7_8`, `7_9`, `7_11`, `7_12` |
| Potsdam | Validation | 1 | `2_10` |
| Potsdam | Test | 14 | `2_13`, `2_14`, `3_13`, `3_14`, `4_13`, `4_14`, `4_15`, `5_13`, `5_14`, `5_15`, `6_13`, `6_14`, `6_15`, `7_13` |

The Potsdam split used here excludes `7_10`. Use the validation tile for checkpoint selection and reserve the test tiles for final evaluation.

The loaders read [Vaihingen](split.json) and [Potsdam](potsdam_reference_split.json) split files.
