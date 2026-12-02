# gpt-6.2-sol review: numerical milestone

Review id `39715787-701d-496a-8ade-e6d162fc2f69`. Numbers-only review; no file access.

- **Milestone verdict: BLOCK promotion; keep shipping Q8_1.** On binary `35d5705`, Q8_K fails all eight pre-registered gates in the 8,192-position run. Identical teacher-forced histories rule out generation drift as the explanation for the measured differences. Mean KL is .06218, but P99 is 1.246 and worst rank is 49,003. The D comparisons also show large worst ranks, so they don’t establish D as a safer alternative.
- **32K memory passes; numerical qualification does not.** All three configurations clear the 700 MiB reserve threshold by 64–74 MiB. Q8_K passes only top-1 and high-confidence agreement. The 128 rows from a repeated prompt aren’t enough to conclude that longer contexts reduce the divergence.
- **Next priority: reproduce and explain the tail failures.** Inspect the worst matched rows to verify token/logit alignment and confirm the rank drops, then rerun the unchanged gates across multiple independent prompts with substantially more 32K rows. Add held-out perplexity and free-running functional tests before reconsidering promotion.

Raw artifacts: `bench/kolibri-7800xt-20261125/hot-audit/goal-numerical/8192/` and
`.../32k/`; summary `.../goal-numerical.md`. The 8K logit dumps are under
`/home/gbo/kolibri-goal-num/8192/` and are 4 GiB per arm.
