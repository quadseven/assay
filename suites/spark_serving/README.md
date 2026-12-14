# spark_serving

Which model should the two GB10 nodes serve, and does serving it across BOTH
boxes beat serving a smaller one on ONE box?

## The question

The fleet's owned inference sits on two GB10 nodes (121 GB usable each,
273 GB/s memory bandwidth). Decode is bandwidth-bound: every token reads every
ACTIVE parameter, so the structural lever is fewer active params, not fewer
bits. That makes the interesting axis MoE sparsity, and the interesting
question whether tensor-parallel across both boxes buys enough capability to
justify consuming the second one.

Unlike `nutrition`, there is no public ground truth to grade against here.
This suite measures SERVING characteristics -- fit, throughput, and whether a
model satisfies the contracts the fleet's real consumers require -- not answer
quality. A model that cannot hold the contract is disqualified regardless of
how it benchmarks elsewhere.

## The contracts a candidate must hold

Taken from what the live consumers actually send, not from a wishlist:

- **tool calling** -- an agentic session without it degrades silently into
  prose rather than erroring
- **`json_object` structured output** -- grug's Elder review parses
  `{"findings": [...]}`; a model that cannot hold the schema produces an empty
  review indistinguishable from a clean one
- **vision** -- the operator talks to Hermes with screenshots daily, so a
  text-only model silently removes a primary way of working
- **context** -- the window has to fit a real agentic session

## Why the cost of the test is part of the result

A two-Spark (TP=2) configuration consumes BOTH boxes, which takes the Ollama
tag library offline with them. Consumers that pin a literal tag
(hermes compression/vision/MoA, the grug cave-coder arm) degrade for the
duration; consumers on the `spark:warm-any` sentinel or a cloud chain do not.
That asymmetry is a real property of the deployment and is recorded per run
rather than treated as setup noise.

## Method

Internal fleet runs use two tools that do not ship in this repository:
`sparkrun` (the fleet's launcher, whose recipe catalogue is the candidate list
and whose `benchmark` verb runs the measurement) and `infra`'s
`smoke_test_consumers.py` (run before and after each sweep to confirm the six
real consumer paths recovered -- a run that leaves a consumer down is a failed
run even if the model measured well).

The standalone harness shipped in this repository splits HTTP IO from contract
grading across two modules:

- `probe.py` -- the thin HTTP client that sends the `json_object`,
  `tool_calling`, `vision`, and decode-throughput requests to
  `/v1/chat/completions` and hands each response body to `contracts.py`.
- `contracts.py` -- pure, unit-testable contract graders with no IO:
  `holds_json_object`, `holds_tool_calling`, `holds_vision`, and `qualifies`
  (which requires every contract to hold rather than averaging a score).

To verify the contract grading rules offline without a model server:

```bash
uv run pytest tests/test_spark_serving_contracts.py
```

## Run the probe

After installing dependencies with `uv sync --locked`, run the standalone probe
against any OpenAI-compatible HTTP endpoint:

```bash
uv run python suites/spark_serving/probe.py --url http://<host>:<port> --model <served-id>
# Example using an RFC 5737 documentation address:
uv run python suites/spark_serving/probe.py --url http://192.0.2.1:8000 --model <served-id>
```

- `--url` (required): base URL of the served endpoint. Must use the `http://`
  or `https://` scheme; `_post` rejects any other scheme with `ValueError`.
- `--model` (required): served model identifier passed in each chat-completions
  request.
- Run with `uv run python` (after `uv sync --locked`) rather than bare
  `python3`: `probe.py` lazily imports `PIL.Image` (`pillow>=10.0` in
  `pyproject.toml`) to generate the red test PNG for the vision probe outside
  the vision request's error handler. Without Pillow installed, `--help`
  succeeds, but running the probe aborts at runtime instead of recording
  `vision: held=False` against the model.

The probe prints a JSON object to stdout with the following fields:

- `model`: the `--model` value passed on the command line
- `url`: the `--url` base URL passed on the command line
- `qualifies`: boolean (`true` only when every contract holds)
- `contracts`: list of verdict objects (`name`, `held`, `detail`) for
  `json_object`, `tool_calling`, and `vision`
- `timings`: wall-clock seconds per contract (`json_object_s`,
  `tool_calling_s`, `vision_s`) plus decode throughput (`decode_tok_s`,
  `decode_tokens`)

## Results

See `results/index.md`. Negative and disqualifying results are published --
a suite that only records wins is not measuring anything.
