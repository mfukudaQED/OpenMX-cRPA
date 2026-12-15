# OpenMX-cRPA input examples

Each calculation needs a new directory, one OpenMX input copied as input.dat (unless the SrVO3 quick-start script specifies a different name), one sidecar copied as crpa.in, and compatible DFT_DATA19. Use the same OpenMX 4.0.1 source and demonstrated CPU toolchain. These inputs demonstrate functionality and reproduction; they are not universally converged material models.

| Example | Input pair / selection | Demonstrated functionality |
|---|---|---|
| [Static materials](materials/README.md) | Existing SrVO3, GaAs, La2CuO4 templates | Static scalar periodic |
| [One-band La2CuO4](M6a_La2CuO4_oneband/README.md) | input.dat + one of four .in files | Issue #1 quadrature/overlap and Issue #2 high-G benchmark |
| [Periodic magnetic/SOC](N1N2_periodic/) | Same-stem .dat and .in | CL, NC, HO, MO, explicit guides, GaAs SOC |
| [Isolated closed shell](C1_isolated/) | Any of the H2 .dat files + crpa.in | AO/HO/MO |
| [Isolated open shell/SOC](C2_isolated/) | Same-stem .dat and .in | CL/NC, MO/custom guides, SOC |
| [Selected output](P1_selected/README.md) | Pairs listed in linked guide | Dynamic/isolated selected elements and presets |
| [Target selection](target_subspace_smoke_20261209/) | Same-stem .dat and .in | Independent target columns and energy interval |

Earlier extended cases ran successfully on their corresponding development versions; the final F2 executable was demonstrated on the B1 benchmark. New clean build and all-mode reruns of this package have not been performed. For ordinary SOC choose symmetry none and TR projection off. Some specialized examples use other supported symmetry settings; inspect the log. See [Usage](../../docs/USAGE.md) for restrictions, [Installation](../../docs/INSTALL.md) for building, and [Release Notes](../../RELEASE_NOTES.md) for the performance comparison.
