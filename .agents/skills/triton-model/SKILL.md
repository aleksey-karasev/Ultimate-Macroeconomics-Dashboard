---
name: triton-model
description: Add or change forecasting models, clustering algorithms and projections served by Triton. Use when modifying inference code, adapter contracts or dashboard model controls.
---

# Change an inference model

Trace the request from `app/core/api_client.py` to the FastAPI adapter and the matching Triton backend. Keep validation and response shaping in the adapter and fitting and prediction in `triton/common/umd_common/`.

## Forecasting

- Implement stateless models in `forecasting.py` and its `run` dispatch. Follow `triton/model_repository/forecast_moving_average/` for `config.pbtxt` and `1/model.py` with `ForecastModelBase.MODEL` set to the model ID. Models with persistent weights can follow Chronos's `initialize` pattern.
- Match `forecast_<id>` to `ModelType` in `forecaster/schemas.py`, `list_models` and any availability check in `forecaster/main.py`. Keep series preparation intact. Wire model parameters through `_render_model_param_inputs` in `app/core/plotting.py`.
- Choose CPU or GPU placement in the model config. The adapter's availability switches do not prevent Triton loading a model at startup.

## Clustering

Extend `clustering.py` under `triton/common/umd_common/` and reuse the `cluster` model. Align `clustering/schemas.py`, `/methods` in `clustering/main.py` and controls in `app/pages/13_clustering_sandbox.py`. Verify row alignment and coordinate count in both 2D and 3D.

## Verify the contract

Preserve one UTF-8 JSON request and response via `TYPE_STRING` tensors `INPUT` and `OUTPUT` with `max_batch_size: 0`. Test invalid data, model errors and unavailable Triton separately. Check the adapter's status mapping and successful response shape using a mocked gRPC client.

Run the service checks for `triton` and the affected adapter. Add deterministic cases to `triton/tests/test_forecasting.py` or `test_clustering.py`. Runtime packages live in `triton/requirements.txt`. Its uv project is the CPU test environment. Report skipped dependencies and whether GPU startup and real inference were exercised.
