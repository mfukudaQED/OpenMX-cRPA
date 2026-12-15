# Third-party notices and license scope

## OpenMX-cRPA

Copyright (C) 2026 Masahiro Fukuda, for the portions for which the author holds the necessary rights.

The author-owned original implementation is licensed under the GNU General Public License, version 3 or (at your option) any later version (SPDX: GPL-3.0-or-later). See [LICENSE](LICENSE) for the complete GPLv3 text. This grant does not relicense third-party material or imply ownership of inherited code. Existing attribution and applicable third-party terms remain in force.

## OpenMX

OpenMX is a separate project distributed under GPLv3. Copyright and attribution remain with the respective rights holders, including Taisuke Ozaki and the contributors identified in individual source files.

Official distribution: https://www.openmx-square.org/download.html  
Documentation: https://www.openmx-square.org/openmx_man4.0/

The source integration scripts use OpenMX-specific anchors and modifications to the input parser, DFT driver, CWF routines and makefile, including the periodic and isolated capture hooks. They generate an integrated source tree from the user's own OpenMX distribution. The applicable upstream license conditions and original notices remain in force. This software does not grant an independent license to upstream code.

## Orbital guide implementation

The attribution in `native/src/CRPA_Guide.c` identifies coefficient normalization and modified Gram–Schmidt independence checking adapted from `omx_p1g3_ao_linear_guide.c`. The original attribution is retained in the source. The later native response, target-selection and Fourier-fill additions are covered by the same author-owned contribution grant only to the extent that the author holds the necessary rights. Its applicable rights and license conditions are not superseded by the grant for original OpenMX-cRPA contributions.

## ELPA and external libraries

The official OpenMX 4.0 distribution includes ELPA (elpa-2018.05.001), with LGPL version 3 and contributor notices in its source files. Preserve those notices when using the OpenMX distribution. Intel oneAPI compilers, Intel MPI and oneMKL are separate dependencies obtained and used under their own terms.

The OpenMX distribution, ELPA source, PAO/VPS databases and compiled binaries are not included. The build scripts are source integration tools, not tools for packaging a redistributable combined work. When redistributing generated sources or binaries, comply with the applicable GPL/LGPL conditions, including license texts, notices, identification of changes and corresponding-source obligations.

- GPLv3: https://www.gnu.org/licenses/gpl-3.0.en.html
- LGPLv3: https://www.gnu.org/licenses/lgpl-3.0.html
