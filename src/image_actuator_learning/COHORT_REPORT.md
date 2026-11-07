# Selected 64-heliostat pilot

Greedy farthest-point EN traversal; complete data; 50 Stage-1 train samples; known faults excluded. No held-out error filtering.

Eligible before selected-PNG audit: 688. Selected: 64 × 50 = 3,200 training observations.
Reserved existing held-out identities: AA36, AF32, AG29, AJ46, AZ33, BA70, BE40.

Ideal surfaces match the 1,277-heliostat Stage-1 run. Model mismatch from real surfaces remains.

Training target counts: {'solar_tower_juelich_lower': 1243, 'multi_focus_tower': 770, 'solar_tower_juelich_upper': 1187}

Validation uses benchmark `test`; final test uses benchmark `validation`, matching the existing FEL loader.
Stage-1 used validation for checkpoint selection; these are conditional-on-Stage-1 splits, not untouched end-to-end test data.

| Heliostat | East m | North m | Training targets |
|---|---:|---:|---|
| AT45 | 40.1 | 118.5 | {'solar_tower_juelich_lower': 24, 'multi_focus_tower': 14, 'solar_tower_juelich_upper': 12} |
| BH70 | 150.8 | 242.6 | {'solar_tower_juelich_upper': 30, 'solar_tower_juelich_lower': 17, 'multi_focus_tower': 3} |
| BH24 | -51.6 | 243.5 | {'multi_focus_tower': 21, 'solar_tower_juelich_lower': 12, 'solar_tower_juelich_upper': 17} |
| AA23 | -57.1 | 25.1 | {'solar_tower_juelich_lower': 26, 'multi_focus_tower': 17, 'solar_tower_juelich_upper': 7} |
| BG47 | 49.5 | 231.3 | {'solar_tower_juelich_lower': 20, 'solar_tower_juelich_upper': 27, 'multi_focus_tower': 3} |
| AW23 | -56.5 | 139.5 | {'multi_focus_tower': 13, 'solar_tower_juelich_lower': 17, 'solar_tower_juelich_upper': 20} |
| AB52 | 70.5 | 29.0 | {'solar_tower_juelich_lower': 33, 'solar_tower_juelich_upper': 13, 'multi_focus_tower': 4} |
| BB60 | 106.5 | 179.6 | {'solar_tower_juelich_upper': 32, 'solar_tower_juelich_lower': 11, 'multi_focus_tower': 7} |
| AH37 | 4.7 | 57.0 | {'solar_tower_juelich_upper': 19, 'solar_tower_juelich_lower': 24, 'multi_focus_tower': 7} |
| BB35 | -3.5 | 180.2 | {'multi_focus_tower': 15, 'solar_tower_juelich_upper': 23, 'solar_tower_juelich_lower': 12} |
| AM59 | 101.6 | 79.5 | {'solar_tower_juelich_lower': 18, 'solar_tower_juelich_upper': 24, 'multi_focus_tower': 8} |
| AM25 | -48.0 | 80.4 | {'solar_tower_juelich_upper': 14, 'multi_focus_tower': 19, 'solar_tower_juelich_lower': 17} |
| BB48 | 53.7 | 179.9 | {'multi_focus_tower': 12, 'solar_tower_juelich_upper': 23, 'solar_tower_juelich_lower': 15} |
| BG59 | 102.3 | 231.0 | {'solar_tower_juelich_upper': 30, 'solar_tower_juelich_lower': 16, 'multi_focus_tower': 4} |
| BH36 | 1.3 | 243.3 | {'multi_focus_tower': 14, 'solar_tower_juelich_upper': 23, 'solar_tower_juelich_lower': 13} |
| BC24 | -51.9 | 189.8 | {'solar_tower_juelich_upper': 15, 'multi_focus_tower': 25, 'solar_tower_juelich_lower': 10} |
| AS34 | -8.3 | 112.6 | {'solar_tower_juelich_upper': 6, 'solar_tower_juelich_lower': 22, 'multi_focus_tower': 22} |
| AW63 | 119.5 | 138.6 | {'solar_tower_juelich_lower': 19, 'solar_tower_juelich_upper': 22, 'multi_focus_tower': 9} |
| AA32 | -17.5 | 24.9 | {'solar_tower_juelich_lower': 25, 'multi_focus_tower': 22, 'solar_tower_juelich_upper': 3} |
| AA42 | 26.5 | 24.6 | {'multi_focus_tower': 9, 'solar_tower_juelich_lower': 29, 'solar_tower_juelich_upper': 12} |
| AX39 | 13.9 | 146.6 | {'solar_tower_juelich_lower': 20, 'solar_tower_juelich_upper': 18, 'multi_focus_tower': 12} |
| BE66 | 133.0 | 208.9 | {'solar_tower_juelich_upper': 14, 'multi_focus_tower': 16, 'solar_tower_juelich_lower': 20} |
| AQ52 | 70.9 | 100.3 | {'solar_tower_juelich_lower': 20, 'multi_focus_tower': 7, 'solar_tower_juelich_upper': 23} |
| AX31 | -21.4 | 146.8 | {'multi_focus_tower': 22, 'solar_tower_juelich_upper': 20, 'solar_tower_juelich_lower': 8} |
| AO40 | 18.1 | 89.9 | {'multi_focus_tower': 13, 'solar_tower_juelich_lower': 15, 'solar_tower_juelich_upper': 22} |
| BE31 | -21.1 | 209.7 | {'solar_tower_juelich_lower': 17, 'solar_tower_juelich_upper': 17, 'multi_focus_tower': 16} |
| BD54 | 80.2 | 198.9 | {'multi_focus_tower': 7, 'solar_tower_juelich_lower': 15, 'solar_tower_juelich_upper': 28} |
| AS59 | 101.7 | 112.0 | {'solar_tower_juelich_lower': 42, 'solar_tower_juelich_upper': 5, 'multi_focus_tower': 3} |
| AX70 | 150.3 | 145.9 | {'solar_tower_juelich_upper': 26, 'solar_tower_juelich_lower': 21, 'multi_focus_tower': 3} |
| AN66 | 132.4 | 84.2 | {'solar_tower_juelich_lower': 23, 'solar_tower_juelich_upper': 17, 'multi_focus_tower': 10} |
| AM32 | -17.2 | 80.2 | {'multi_focus_tower': 19, 'solar_tower_juelich_upper': 13, 'solar_tower_juelich_lower': 18} |
| BE38 | 9.7 | 209.6 | {'multi_focus_tower': 20, 'solar_tower_juelich_lower': 20, 'solar_tower_juelich_upper': 10} |
| AS27 | -39.0 | 112.7 | {'solar_tower_juelich_upper': 13, 'solar_tower_juelich_lower': 21, 'multi_focus_tower': 16} |
| AG28 | -34.9 | 52.6 | {'multi_focus_tower': 16, 'solar_tower_juelich_upper': 13, 'solar_tower_juelich_lower': 21} |
| AG57 | 92.6 | 51.9 | {'solar_tower_juelich_upper': 13, 'solar_tower_juelich_lower': 31, 'multi_focus_tower': 6} |
| BA54 | 80.1 | 170.8 | {'solar_tower_juelich_upper': 25, 'multi_focus_tower': 7, 'solar_tower_juelich_lower': 18} |
| BA66 | 132.8 | 170.5 | {'solar_tower_juelich_upper': 28, 'solar_tower_juelich_lower': 14, 'multi_focus_tower': 8} |
| BC42 | 27.3 | 189.4 | {'solar_tower_juelich_upper': 21, 'multi_focus_tower': 12, 'solar_tower_juelich_lower': 17} |
| BA29 | -29.9 | 171.4 | {'solar_tower_juelich_lower': 18, 'solar_tower_juelich_upper': 24, 'multi_focus_tower': 8} |
| AE47 | 48.6 | 42.9 | {'multi_focus_tower': 7, 'solar_tower_juelich_lower': 27, 'solar_tower_juelich_upper': 16} |
| BH52 | 71.6 | 242.9 | {'solar_tower_juelich_upper': 29, 'multi_focus_tower': 5, 'solar_tower_juelich_lower': 16} |
| BH42 | 27.7 | 243.1 | {'solar_tower_juelich_upper': 24, 'solar_tower_juelich_lower': 13, 'multi_focus_tower': 13} |
| AP46 | 44.5 | 95.0 | {'solar_tower_juelich_lower': 26, 'solar_tower_juelich_upper': 15, 'multi_focus_tower': 9} |
| AI52 | 70.7 | 61.3 | {'solar_tower_juelich_lower': 23, 'solar_tower_juelich_upper': 22, 'multi_focus_tower': 5} |
| AZ24 | -52.0 | 163.0 | {'solar_tower_juelich_upper': 25, 'multi_focus_tower': 12, 'solar_tower_juelich_lower': 13} |
| BF71 | 155.1 | 219.5 | {'solar_tower_juelich_lower': 24, 'multi_focus_tower': 12, 'solar_tower_juelich_upper': 14} |
| BF23 | -56.2 | 220.6 | {'solar_tower_juelich_lower': 20, 'multi_focus_tower': 21, 'solar_tower_juelich_upper': 9} |
| AY58 | 97.6 | 154.0 | {'solar_tower_juelich_lower': 11, 'solar_tower_juelich_upper': 33, 'multi_focus_tower': 6} |
| AC37 | 4.5 | 34.0 | {'solar_tower_juelich_upper': 12, 'solar_tower_juelich_lower': 26, 'multi_focus_tower': 12} |
| AT39 | 13.8 | 118.6 | {'multi_focus_tower': 18, 'solar_tower_juelich_lower': 28, 'solar_tower_juelich_upper': 4} |
| AH23 | -57.0 | 57.3 | {'solar_tower_juelich_upper': 18, 'multi_focus_tower': 11, 'solar_tower_juelich_lower': 21} |
| AF42 | 26.6 | 47.6 | {'solar_tower_juelich_upper': 9, 'solar_tower_juelich_lower': 25, 'multi_focus_tower': 16} |
| BG30 | -25.2 | 231.6 | {'solar_tower_juelich_upper': 13, 'solar_tower_juelich_lower': 12, 'multi_focus_tower': 25} |
| BE48 | 53.7 | 209.4 | {'solar_tower_juelich_upper': 28, 'solar_tower_juelich_lower': 20, 'multi_focus_tower': 2} |
| AR65 | 128.1 | 105.9 | {'solar_tower_juelich_lower': 21, 'solar_tower_juelich_upper': 24, 'multi_focus_tower': 5} |
| BG64 | 124.3 | 230.9 | {'solar_tower_juelich_lower': 12, 'solar_tower_juelich_upper': 35, 'multi_focus_tower': 3} |
| BF43 | 31.8 | 220.1 | {'solar_tower_juelich_lower': 22, 'solar_tower_juelich_upper': 12, 'multi_focus_tower': 16} |
| BD71 | 155.1 | 198.4 | {'solar_tower_juelich_lower': 15, 'multi_focus_tower': 13, 'solar_tower_juelich_upper': 22} |
| BF55 | 84.6 | 219.9 | {'solar_tower_juelich_lower': 22, 'multi_focus_tower': 13, 'solar_tower_juelich_upper': 15} |
| AZ42 | 27.2 | 162.5 | {'solar_tower_juelich_upper': 23, 'solar_tower_juelich_lower': 18, 'multi_focus_tower': 9} |
| BC31 | -21.1 | 189.6 | {'multi_focus_tower': 25, 'solar_tower_juelich_upper': 11, 'solar_tower_juelich_lower': 14} |
| AF33 | -13.0 | 47.9 | {'multi_focus_tower': 19, 'solar_tower_juelich_lower': 24, 'solar_tower_juelich_upper': 7} |
| BC64 | 124.1 | 188.9 | {'solar_tower_juelich_lower': 16, 'solar_tower_juelich_upper': 28, 'multi_focus_tower': 6} |
| AK41 | 22.3 | 70.7 | {'solar_tower_juelich_lower': 15, 'multi_focus_tower': 18, 'solar_tower_juelich_upper': 17} |

## Live readiness verification

All 3,200 selected training observations passed the actual PAINT parser and produced finite nonempty baseline flux images at 25×25 surface points and ten rays. This is a readiness check, not evidence of reconstruction accuracy.

Training-only exclusions: AS70, BB73, AK47, AW54, AX46, BE61, AT50.
