# Real deflectometry scaling cohorts

Manifest SHA-256: `a55c511b006dfba55b42ddfa5a3adc48f19e411cfbeb83c2611d69df94601b4f`

| cohort | heliostats | train pairs | validation pairs | test pairs |
|---|---:|---:|---:|---:|
| train-125 | 125 | 6211/6250 | 2488/2500 | 2480/2500 |
| train-250 | 250 | 12424/12500 | 4971/5000 | 4965/5000 |
| train-360 | 360 | 17880/18000 | 7155/7200 | 7158/7200 |
| heldout-12 | 12 | 599/600 | 234/240 | 238/240 |

The 125 set is a prefix of 250, which is a prefix of 360. The held-out heliostats are absent from every training set.
