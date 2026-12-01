# Pipeline versions per benchmark tag

Exact `lab/s1/pipeline.py` source used for each `results/s1/bench_<tag>.json`.
`sha256(file)[:16]` equals `config.pipeline_sha` in the matching JSON.
Added to the repo after the Colab runs (the runs themselves used these exact files).

| Tag | File | `pipeline_sha` |
|---|---|---|
| baseline | `pipeline_baseline.py` | `39106c29a962b173` |
| workers8 | `pipeline_workers8.py` | `11c41c33139d9ed7` |
| gpu_prep | `pipeline_gpu_prep.py` | `1ccfb4838f46390c` |
| batch_nosync | `pipeline_batch_nosync.py` | `57892eaa5400c244` |
| amp_fp16 | `pipeline_amp_fp16.py` (= current `lab/s1/pipeline.py`) | `308a06b4d30f9b23` |
