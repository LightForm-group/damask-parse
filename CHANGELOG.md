
<a name="v0.7.0"></a>
## [v0.7.0](https://github.com/LightForm-group/damask-parse/compare/v0.6.2...v0.7.0) - 2026.12.18

### ✨ Features

* record solver versions from DAMASK startup banners

### 🐛 Bug Fixes

* unlock patched tornado for development on Python 3.11+
* unlock patched filelock for development on Python 3.11+
* default DAMASK version checks to the grid solver

### 👷 Build changes

* restrict all development dependencies to Python 3.11+
* **deps:** bump pillow from 12.2.0 to 12.3.0
* **deps-dev:** bump virtualenv from 20.36.1 to 21.14.13
* **deps-dev:** bump tornado from 6.5.5 to 6.5.8


<a name="v0.6.2"></a>
## [v0.6.2](https://github.com/LightForm-group/damask-parse/compare/v0.6.1...v0.6.2) - 2026.04.16

### 🐛 Bug Fixes

* remove misleading example/roadmap from readme

### 👷 Build changes

* try to include test files and data in dist
* **deps:** bump pillow from 12.0.0 to 12.2.0
* **deps:** bump fonttools from 4.60.1 to 4.60.2
* **deps-dev:** bump tornado from 6.5.2 to 6.5.5
* **deps-dev:** bump pygments from 2.19.2 to 2.20.0
* **deps-dev:** bump virtualenv from 20.35.4 to 20.36.1


<a name="v0.6.1"></a>
## [v0.6.1](https://github.com/LightForm-group/damask-parse/compare/v0.6.0...v0.6.1) - 2026.04.16

### 🐛 Bug Fixes

* more robust stdout parsing


<a name="v0.6.0"></a>
## [v0.6.0](https://github.com/LightForm-group/damask-parse/compare/v0.5.1...v0.6.0) - 2026.03.11

### ✨ Features

* expose `parallel` bool arg to `visualise_static_outputs` and `generate_viz`


<a name="v0.5.1"></a>
## [v0.5.1](https://github.com/LightForm-group/damask-parse/compare/v0.5.0...v0.5.1) - 2025.11.23

### 🐛 Bug Fixes

* parsing stdout when cut back occurs


<a name="v0.5.0"></a>
## [v0.5.0](https://github.com/LightForm-group/damask-parse/compare/v0.4.2...v0.5.0) - 2025.11.22

### ✨ Features

* return increments in `get_volume/phase/field_data` as a numpy array


<a name="v0.4.2"></a>
## [v0.4.2](https://github.com/LightForm-group/damask-parse/compare/v0.4.1...v0.4.2) - 2025.11.21

### 🐛 Bug Fixes

* type error on py3.9


<a name="v0.4.1"></a>
## [v0.4.1](https://github.com/LightForm-group/damask-parse/compare/v0.4.0...v0.4.1) - 2025.11.10

### 🐛 Bug Fixes

* update release workflow poetry version


<a name="v0.4.0"></a>
## [v0.4.0](https://github.com/LightForm-group/damask-parse/compare/v0.3.0...v0.4.0) - 2025.11.10

### ✨ Features

* support Python 3.13

### 👷 Build changes

* **deps-dev:** bump jinja2 from 3.1.4 to 3.1.5


<a name="v0.3.0"></a>
## [v0.3.0](https://github.com/LightForm-group/damask-parse/compare/v0.2.30...v0.3.0) - 2025.10.28

### ✨ Features

* add initial conditions to `write_geom`


<a name="v0.2.30"></a>
## [v0.2.30](https://github.com/LightForm-group/damask-parse/compare/v0.2.29...v0.2.30) - 2024.10.30

### 🐛 Bug Fixes

* support new and old DAMASK Grid formats for HDF5


<a name="v0.2.29"></a>
## [v0.2.29](https://github.com/LightForm-group/damask-parse/compare/v0.2.28...v0.2.29) - 2024.10.16

### 🐛 Bug Fixes

* specify version files to update in commitizen pyproject.toml block


<a name="v0.2.28"></a>
## [v0.2.28](https://github.com/LightForm-group/damask-parse/compare/v0.2.27...v0.2.28) - 2024.10.16

### 🐛 Bug Fixes

* try to get poetry to build the correct commit

### 👷 Build changes

* merge branch 'master' of https://github.com/LightForm-group/damask-parse


<a name="v0.2.27"></a>
## [v0.2.27](https://github.com/LightForm-group/damask-parse/compare/v0.2.26...v0.2.27) - 2024.10.16

### 🐛 Bug Fixes

* use damask version 3 in pyproject.yaml

### 👷 Build changes

* merge branch 'master' of https://github.com/LightForm-group/damask-parse


<a name="v0.2.26"></a>
## [v0.2.26](https://github.com/LightForm-group/damask-parse/compare/v0.2.25...v0.2.26) - 2024.10.16

### 🐛 Bug Fixes

* release GA workflow

### 👷 Build changes

* merge branch 'master' of https://github.com/LightForm-group/damask-parse


<a name="v0.2.25"></a>
## [v0.2.25](https://github.com/LightForm-group/damask-parse/compare/v0.2.24...v0.2.25) - 2024.10.16

### 🐛 Bug Fixes

* add missing git-changelog template
* move classifiers to pyproject.toml

### 👷 Build changes

* add release github actions workflow
* use pyproject.toml, pre-commit, and commitizen


<a name="v0.2.24"></a>
## [v0.2.24](https://github.com/LightForm-group/damask-parse/compare/v0.2.23...v0.2.24) - 2023.12.13

### 🐛 Bug Fixes

* support alpha 7 in `utils.spread_orientations`


<a name="v0.2.23"></a>
## [v0.2.23](https://github.com/LightForm-group/damask-parse/compare/v0.2.22...v0.2.23) - 2023.06.30

### 🐛 Bug Fixes

* whitespace
* various fixes for generate_viz/use within matflow


<a name="v0.2.22"></a>
## [v0.2.22](https://github.com/LightForm-group/damask-parse/compare/v0.2.21...v0.2.22) - 2023.06.29

### ♻ Code Refactoring

* add generate_viz from matflow-damask

### ✨ Features

* support generating material and load files on Windows (line endings)
* support v3.0.0-alpha7 in geom and load writers and HDF5 parser


<a name="v0.2.21"></a>
## [v0.2.21](https://github.com/LightForm-group/damask-parse/compare/v0.2.20...v0.2.21) - 2022.08.08

### ✨ Features

* add func spread_orientations

### 👷 Build changes

* prep for v0.2.21


<a name="v0.2.20"></a>
## [v0.2.20](https://github.com/LightForm-group/damask-parse/compare/v0.2.19...v0.2.20) - 2022.03.11

### 🐛 Bug Fixes

* most recent changelog date


<a name="v0.2.19"></a>
## [v0.2.19](https://github.com/LightForm-group/damask-parse/compare/v0.2.18...v0.2.19) - 2022.02.15

### ✨ Features

* add solver and initial_conditions support


<a name="v0.2.18"></a>
## [v0.2.18](https://github.com/LightForm-group/damask-parse/compare/v0.2.17...v0.2.18) - 2021.12.20


<a name="v0.2.17"></a>
## [v0.2.17](https://github.com/LightForm-group/damask-parse/compare/v0.2.16...v0.2.17) - 2021.11.09


<a name="v0.2.16"></a>
## [v0.2.16](https://github.com/LightForm-group/damask-parse/compare/v0.2.15...v0.2.16) - 2021.10.13


<a name="v0.2.15"></a>
## [v0.2.15](https://github.com/LightForm-group/damask-parse/compare/v0.2.14...v0.2.15) - 2021.10.05


<a name="v0.2.14"></a>
## [v0.2.14](https://github.com/LightForm-group/damask-parse/compare/v0.2.13...v0.2.14) - 2021.09.24


<a name="v0.2.13"></a>
## [v0.2.13](https://github.com/LightForm-group/damask-parse/compare/v0.2.12...v0.2.13) - 2021.08.14


<a name="v0.2.12"></a>
## [v0.2.12](https://github.com/LightForm-group/damask-parse/compare/v0.2.11...v0.2.12) - 2021.08.12


<a name="v0.2.11"></a>
## [v0.2.11](https://github.com/LightForm-group/damask-parse/compare/v0.2.10...v0.2.11) - 2021.08.06


<a name="v0.2.10"></a>
## [v0.2.10](https://github.com/LightForm-group/damask-parse/compare/v0.2.9...v0.2.10) - 2021.01.25


<a name="v0.2.9"></a>
## [v0.2.9](https://github.com/LightForm-group/damask-parse/compare/v0.2.8...v0.2.9) - 2021.01.25


<a name="v0.2.8"></a>
## [v0.2.8](https://github.com/LightForm-group/damask-parse/compare/v0.2.7...v0.2.8) - 2021.01.19


<a name="v0.2.7"></a>
## [v0.2.7](https://github.com/LightForm-group/damask-parse/compare/v0.2.6...v0.2.7) - 2021.01.11


<a name="v0.2.6"></a>
## [v0.2.6](https://github.com/LightForm-group/damask-parse/compare/v0.2.5...v0.2.6) - 2021.01.10


<a name="v0.2.5"></a>
## [v0.2.5](https://github.com/LightForm-group/damask-parse/compare/v0.2.4...v0.2.5) - 2021.01.10


<a name="v0.2.4"></a>
## [v0.2.4](https://github.com/LightForm-group/damask-parse/compare/v0.2.3...v0.2.4) - 2020.12.16


<a name="v0.2.3"></a>
## [v0.2.3](https://github.com/LightForm-group/damask-parse/compare/v0.2.2...v0.2.3) - 2020.10.06


<a name="v0.2.2"></a>
## [v0.2.2](https://github.com/LightForm-group/damask-parse/compare/v0.2.1...v0.2.2) - 2020.10.01


<a name="v0.2.1"></a>
## [v0.2.1](https://github.com/LightForm-group/damask-parse/compare/v0.2.0...v0.2.1) - 2020.09.29


<a name="v0.2.0"></a>
## [v0.2.0](https://github.com/LightForm-group/damask-parse/compare/v0.1.15...v0.2.0) - 2020.09.29


<a name="v0.1.15"></a>
## [v0.1.15](https://github.com/LightForm-group/damask-parse/compare/v0.1.14...v0.1.15) - 2020.08.25


<a name="v0.1.14"></a>
## [v0.1.14](https://github.com/LightForm-group/damask-parse/compare/v0.1.13...v0.1.14) - 2020.08.23


<a name="v0.1.13"></a>
## [v0.1.13](https://github.com/LightForm-group/damask-parse/compare/v0.1.12...v0.1.13) - 2020.08.22


<a name="v0.1.12"></a>
## [v0.1.12](https://github.com/LightForm-group/damask-parse/compare/v0.1.11...v0.1.12) - 2020.08.22


<a name="v0.1.11"></a>
## [v0.1.11](https://github.com/LightForm-group/damask-parse/compare/v0.1.10...v0.1.11) - 2020.08.18


<a name="v0.1.10"></a>
## [v0.1.10](https://github.com/LightForm-group/damask-parse/compare/v0.1.9...v0.1.10) - 2020.07.28


<a name="v0.1.9"></a>
## [v0.1.9](https://github.com/LightForm-group/damask-parse/compare/v0.1.8...v0.1.9) - 2020.06.26


<a name="v0.1.8"></a>
## [v0.1.8](https://github.com/LightForm-group/damask-parse/compare/v0.1.7...v0.1.8) - 2020.06.09


<a name="v0.1.7"></a>
## [v0.1.7](https://github.com/LightForm-group/damask-parse/compare/v0.1.6...v0.1.7) - 2020.04.03


<a name="v0.1.6"></a>
## [v0.1.6](https://github.com/LightForm-group/damask-parse/compare/v0.1.5...v0.1.6) - 2020.04.03


<a name="v0.1.5"></a>
## [v0.1.5](https://github.com/LightForm-group/damask-parse/compare/v0.1.4...v0.1.5) - 2020.02.21


<a name="v0.1.4"></a>
## [v0.1.4](https://github.com/LightForm-group/damask-parse/compare/v0.1.3...v0.1.4) - 2020.02.12


<a name="v0.1.3"></a>
## [v0.1.3](https://github.com/LightForm-group/damask-parse/compare/v0.1.2...v0.1.3) - 2020.02.12


<a name="v0.1.2"></a>
## [v0.1.2](https://github.com/LightForm-group/damask-parse/compare/v0.1.1...v0.1.2) - 2019.09.08


<a name="v0.1.1"></a>
## [v0.1.1](https://github.com/LightForm-group/damask-parse/compare/v0.1.0...v0.1.1) - 2019.05.22


<a name="v0.1.0"></a>
## v0.1.0 - 2019.05.22

