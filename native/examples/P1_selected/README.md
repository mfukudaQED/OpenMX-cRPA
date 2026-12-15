# Selected-output examples

Copy the sidecar as crpa.in and the corresponding OpenMX input as input.dat in a new run directory with compatible DFT_DATA19.

| Sidecar | OpenMX input | Expected rows | Feature |
|---|---|---:|---|
| gaas_dynamic.in | ../N1N2_periodic/gaas_soc.dat | 24 | SOC, full q, three frequencies, two R, four elements |
| h_nc_dynamic_auto.in | ../N1N2_periodic/h_nc.dat | 24 | magnetic unitary q-star, dynamic selection |
| i2_hubbard.in | ../C2_isolated/i2_soc.dat | 56 | isolated SOC, distributed solve, Hubbard preset |
| h2_mo_distance.in | ../C2_isolated/h2_nc_mo.dat | 8 | isolated MO, distance preset |
| h2_custom_onsite.in | ../C2_isolated/h2_nc_custom.dat | 32 | isolated complex guide, explicit site, root-dense solve |

Five earlier normal-execution cases produced the expected outputs. Four cases (88 rows) agreed with saved full output at the established tolerance; a separate same-capture I2 comparison (56 rows) agreed to roundoff, while independent SCF/CWF runs differed by several meV. These are functionality demonstrations; the final F2 executable has not been retested on each case. No independent comparison driver is required for normal use. See [Usage](../../../docs/USAGE.md).
