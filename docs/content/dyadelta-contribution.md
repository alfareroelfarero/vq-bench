# Dyadelta — candidate quantizer

Proposed contribution by Igor Labadin. Based on RIQ Tangent Next, source Git blob `30ca1959c79f9363806bca128d0b995c31b2e55d` from the Dyadelta research repository. The numerical implementation is unchanged: only identifiers, attribution and additional tests have been added. Original license and notice are retained; upstream licensing acceptance and copyright clearance must be confirmed before submission. No change to the benchmark's MIT license, existing quantizers, metric implementation or official results.

## Method

Four learned unit anchors, Householder coordinates, scalar tangent-direction quantization and a group-specific 8-bit angular index. In unit mode, each code is `b*d/8+1` bytes; non-unit mode adds a 4-byte norm. The shared model is counted by VQ-Bench. Scoring uses packed indices directly; the model cache contains only deterministic decoded model bytes.

Primary settings: b=2 or 4, sweeps=0, debias=false. Unit=true only for normalized datasets. Llama uses unit=false and requires separate validation. The non-unit path is not a new measured result.

## Verify

```sh
cargo test --locked
cargo run --release --locked -- show quantizers
cargo run --release --locked -- run configs/dyadelta-normalized.json --dry-run --stream
cargo run --release --locked -- run configs/dyadelta-llama.json --dry-run --stream
```

Dry-run requires local formatted data for the listed datasets. Download each with the upstream data get command; the benchmark uses VIBE. Preserve source/format hashes and hardware provenance. For large datasets, run one dataset per config and retain JSON/raw output before removing any codes. The two comparison configs preserve all upstream December method sweeps and add Dyadelta. Same nominal bits are not necessarily identical serialized size.

Prior three-dataset results were obtained by the author using the same numeric implementation under its former name and the pinned upstream commit `10250332708c4b09fad60feb7301486ea4c3d786`. They are preliminary, one seed, 1000 queries and 100 candidates per query, not official results. No result file or dashboard is altered by this contribution. New native validation and reruns on all ten datasets are required. No claim of production safety or universal superiority.
