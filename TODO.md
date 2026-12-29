# TODO

> Flat backlog of the features still to implement and bugs still to fix.
> Completed work is reflected in `AGENTS.md` (delivered architecture) and the git
> history — this file tracks only what remains open.

## Short-term

* Verify the updated Triton image on an NVIDIA host. Check readiness and run Chronos, XGBoost and cuML clustering through the HTTP adapters. Confirm CUDA execution in the server logs.
* Use ISO codes in World Bank charts when the entire country lookup is empty. Currently `with_country_names` can reference a missing `country_name` column.
* Show the existing data-unavailable message on Demography when a population or labour-force series is empty. The bubble chart currently tries to join a frame with no columns.

## Long-term

* Interactive graph networks visualizing connections between countries in the global economy; dedicated graph-based analysis pages.

## Backlog

* New data source: Maddison Project Database.
* Dynamic, LLM-based macroeconomics reports rendered as documents.
