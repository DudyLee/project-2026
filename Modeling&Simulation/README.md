# Part 2 — Tower A modeling and simulation

This folder contains the Revit and Rhino models, Grasshopper definitions, and simulation data for the photovoltaic shading devices (PVSDs) at HKUST Tower A. The study compares indoor daylight and PV electricity generation at four fixed louver angles (0°, 30°, 60°, and 90°) across ten rooms.

| If you want to… | Start here |
| --- | --- |
| Open the building, site, or louver models | Download **all 22 parts** of the [Tower A model archive](./TowerA-Models-Split-Archive/) and follow the instructions below. |
| Inspect one room | Open its `_RoomSolid.3dm` file directly in Rhino. |
| Explore the modeling and simulation workflow | See the [three Grasshopper definitions](#grasshopper-definitions). |
| Analyze the results or train a model | Extract the [standalone data ZIP](./Project_ML_File-20261216T044754Z-1-001.zip). It contains both CSV datasets. |

## How to extract the four models

**One ZIP archive, 22 parts, four models.** The suffixes `.001` through `.022` indicate the order of the pieces. Each piece contains a consecutive range of bytes from the same ZIP. The boundaries can fall inside a model file, so all 22 pieces are required even if you only need one model.

1. Download the repository using **Code → Download ZIP** and extract the download, or use a local Git clone. Open [TowerA-Models-Split-Archive](./TowerA-Models-Split-Archive/).
2. Check that `TowerA-models.zip.001` through `TowerA-models.zip.022` are together in the same folder. Keep their original names. Parts 001–021 are 23 MiB each. Part 022 is about 15.4 MiB.
3. In 7-Zip File Manager, select **`TowerA-models.zip.001`** and click **Extract**. 7-Zip reads the remaining parts in order. If the first pass produces `TowerA-models.zip`, extract that ZIP once more.
4. Check that the output contains the four files listed below. If extraction reports an unexpected end of data, check for missing parts, incomplete downloads, or duplicate names such as `(1)`.

### Alternative for macOS and Linux

From the directory containing the 22 parts, run the following commands. The three-digit suffixes keep the parts in numerical order.

```sh
cat TowerA-models.zip.[0-9][0-9][0-9] > TowerA-models.zip
unzip -t TowerA-models.zip && unzip TowerA-models.zip -d TowerA-models
```

### Files inside the model archive

| File | Purpose |
| --- | --- |
| `TA_test.rvt` | Source Revit model for Tower A. Use it to inspect room numbers, exterior windows, and the element IDs that link the geometry to the BIM data. |
| `Site_model.3dm` | Rhino site context, including terrain and vegetation, used to assess surrounding obstructions. |
| `Louver_modelling.3dm` | Rhino working model for the window geometry and adjustable PV shading louvers. |
| `HKUST_TA_Solar_Test.3dm` | Rhino analysis scene for studying solar exposure and shading at Tower A. |

## Grasshopper definitions

| File | Purpose |
| --- | --- |
| [Room_extract.gh](./Room_extract.gh) | Extracts room geometry from Revit spatial elements through Rhino.Inside.Revit for use as room solids in Rhino. |
| [Louver_parameter.gh](./Louver_parameter.gh) | Uses Revit window geometry and room associations to generate parametric PV louvers and identify exterior glazing surfaces. |
| [Solar_radiation&daylight_simulation.gh](./Solar_radiation%26daylight_simulation.gh) | Uses Ladybug and Honeybee components to evaluate incident radiation, define room sensor grids, simulate annual daylight, and calculate PV generation. |

For the Revit-linked definitions, open `TA_test.rvt` and launch Grasshopper through Rhino.Inside.Revit. For the simulation definition, check the Rhino geometry references, the local EPW weather file path, and the output directories before running a case. The annual daylight calculation uses Radiance.

## Room solids

Each Rhino file contains the geometry of one room. The prefix matches `Room_ID` in the datasets. The same room geometry is used for all four louver angles.

| Sample role | Rhino files |
| --- | --- |
| Training — seven cluster representatives | `BM223_RoomSolid.3dm`, `BM432_RoomSolid.3dm`, `BM441_RoomSolid.3dm`, `BM522_RoomSolid.3dm`, `BM608_RoomSolid.3dm`, `LM608_RoomSolid.3dm`, `LM703_RoomSolid.3dm` |
| Independent testing — three rooms | `BM532_RoomSolid.3dm`, `BM702_RoomSolid.3dm`, `BMG26_RoomSolid.3dm` |

## Simulation and machine learning data

Extract [Project_ML_File-20261216T044754Z-1-001.zip](./Project_ML_File-20261216T044754Z-1-001.zip) with a standard ZIP utility. Despite the `-001` in its name, this archive is complete on its own. The extracted `Project_ML_File/` folder contains three files.

| File | Contents |
| --- | --- |
| `SEND_BIM_476Rooms.csv` | One row per window-bearing room in Tower A. Includes room and window geometry, orientation, annual irradiation, obstruction ratio, and Revit window IDs. |
| `SEND_ML_BIM_EPW_07-18.csv` | 175,200 hourly records combining BIM features, weather, daylight metrics, and AC electricity generation for 10 rooms × 4 angles × 4,380 hours. |
| `SEND_README.txt` | Field definitions, units, time indexing, and training/test assignments. Its earlier filename `SEND_ML_Hourly_07-18.csv` refers to the hourly CSV listed above. |

Use `Room_ID` to join the datasets. Each hourly row represents one room, one angle, and one hour from 07:00 through 18:00 inclusive. `F_300_fraction` is the fraction of work-plane sensors reaching at least 300 lux in that hour. `PV_AC_kWh` is the AC electricity generated during that hour. For cross-room evaluation, keep all hours and angles of each room together using `Sample_Role`.
