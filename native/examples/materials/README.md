# Material examples

Sample inputs for static weighted cRPA calculations with OpenMX-cRPA. The examples use reciprocal Coulomb factors and direct screening. Each material has one shared OpenMX electronic-structure input and a choice of cRPA sidecars with different dielectric cutoffs.

| Material | OpenMX input | Coulomb cutoff (Ry) | Dielectric cutoff (Ry) |
|---|---|---:|---|
| SrVO3 | [SrVO3_t2g.dat](../SrVO3_t2g_reciprocal/SrVO3_t2g.dat) | 80 | [5](SrVO3/eps05/crpa.in), [10](SrVO3/eps10/crpa.in), [20](SrVO3/eps20/crpa.in), [40](SrVO3/eps40/crpa.in), [80](SrVO3/eps80/crpa.in) |
| GaAs | [input.dat](GaAs/input.dat) | 80 | [10](GaAs/eps10/crpa.in), [20](GaAs/eps20/crpa.in), [40](GaAs/eps40/crpa.in), [80](GaAs/eps80/crpa.in) |
| La2CuO4 | [input.dat](La2CuO4/input.dat) | 81 | [3](La2CuO4/eps03/crpa.in), [5](La2CuO4/eps05/crpa.in), [10](La2CuO4/eps10/crpa.in), [20](La2CuO4/eps20/crpa.in), [40](La2CuO4/eps40/crpa.in), [81](La2CuO4/eps81/crpa.in) |

To use a sample, copy the selected material's OpenMX input and the desired `epsNN/crpa.in` to a fresh run directory. The sidecar must be named `crpa.in`. Provide a compatible local `DFT_DATA19` directory containing the PAO and VPS files specified in the OpenMX input, and adjust the MPI rank count, OpenMP thread count, and `CRPA.Qgroups` to the allocated resources. Follow the [usage guide](../../../docs/USAGE.md) for installation-independent execution instructions and [method documentation](../../../docs/METHOD.md) for the cutoff definitions.

Full-screening examples omit `CRPA.Dielectric.Cutoff.Ry`. The reduced-cutoff examples retain the full bare Coulomb cutoff while restricting the dielectric basis. These samples are not convergence recommendations. They can require substantial computational resources and have not all been rerun with the public release. For a small installation check, use the existing [lightweight SrVO3 example](../../../docs/USAGE.md#1-prepare-an-input-directory).
