Dear Editor,

We submit the manuscript "Cold-Start Forecasting under Domain Shift: Reliability-Gated Metadata Graphs and Local Calibration" for consideration in Engineering Applications of Artificial Intelligence.

The paper addresses a practical engineering AI problem: forecasting for newly deployed entities before local target history is available. Using building energy forecasting as a large-scale testbed, we evaluate whether metadata-induced graph priors improve strict inductive cold-start forecasting under leave-building-out and leave-site-out protocols.

The contribution is a diagnostic benchmark and reliability-aware deployment protocol rather than a new graph architecture. Across controlled comparisons, metadata-induced graph priors do not robustly improve over metadata-only baselines. A validation-selected reliability gate reduces graph negative transfer from 48.3% to 9.1% by using message passing only for buildings with reliable train-neighbor structure. We then explain why graph use must be gated: the dominant recoverable error is a local building-specific offset that is poorly predicted from static metadata or metadata-neighbor structure. A simple one-day residual calibration removes 46--51% of cold-start error in BDG2, with qualitative validation on IDEAL residential homes. A conditional subgroup analysis identifies a bounded setting where graph gains are consistent with dense-campus operational coupling.

We believe the manuscript fits EAAI because it evaluates AI methods under realistic engineering deployment constraints, emphasizes reproducible protocols, and converts a negative graph-learning result into practical guidance for cold-start forecasting systems.

The manuscript is original, is not under consideration elsewhere, and all authors have approved the submission. Competing interest, funding, data availability, and AI-assisted writing declarations are included in the manuscript and can be adjusted to journal format during submission.

Sincerely,

The Authors
