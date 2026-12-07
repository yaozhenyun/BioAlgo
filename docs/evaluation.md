# Scientific evaluation

A candidate receives expression, spatial coordinates and permitted auxiliary inputs. In the supplied-reference condition it can use the provided normal spots. In the inferred-reference condition it must estimate its own normal reference. The model chooses its grouping algorithm and number of subclones.

For simulated subclones, the evaluator matches predicted groups one-to-one to known clones within each tissue using the frozen overlap criterion. A result such as **31/72** means that 31 of 72 true clones were matched across the evaluated positive tissues. Report the number of predicted groups alongside this figure. Also report how many negative tissues produced any clone calls. A method can recover more true groups by splitting predictions too aggressively.

CNA evaluation compares genomic profiles on a common scoring domain. The active real-data configuration names the relative-to-CopyKAT 10% protocol. The detailed metric rules and simulation gates are in the release configuration and evaluator. Matched bulk DNA gives a patient-level comparison and does not establish a DNA label for every spot. WGD has a separate truth and output contract.

The developmental workflow measures standalone grouping modules and complete candidates through their ordinary entry point. A module can perform well in isolation and lose its benefit when the complete program filters or reassigns its groups. Independent reports are reserved for qualification. See [the release notes](releases.md) for measured examples.
