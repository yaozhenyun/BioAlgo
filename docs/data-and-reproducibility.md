# Data and reproducibility

The public source contains the research software, simulation logic, candidate seeds, benchmark definitions, original first-party development code and selected aggregate measurements. The actual patient matrices, H&E slides, matched DNA, private case-level outputs, provider transcripts, credentials and licensed literature collections require separate access.

Use the [public cohort catalog](../cna_wgd_agent/data/public-catalog.json) to identify accessions and available reference types. Check the original data provider's access rules. The [preparation scripts](../cna_wgd_agent/scripts) describe how records, expression matrices, genomic coordinates and benchmark inputs are assembled. Archived benchmark configs may refer to files stored alongside the original installation.

For a scientific replay, use the recorded runtime, candidate image, model-authored source, observation manifests, evaluator version and reference masks associated with the original result. A matching development score alone does not prove that these inputs or partitions were identical. Training, selection and independent qualification serve different purposes.

Server examples use the deployment root `/opt/bioalgo` and the SSH alias `bioalgo-server`. Configure these for your deployment. Infrastructure receipts, integrity signatures over private artifacts and previous run state cannot be reconstructed by cloning this repository. Historical sealing and installation scripts describe their original layout and require authenticated local assets.
