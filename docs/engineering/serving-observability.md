# Serving observability and cost

An LLM can appear fast in a single request and still fail under real arrival rates. Track time to first token for responsiveness, time between emitted tokens for stream smoothness, and end-to-end duration for the full request. Record input and output length, accelerator memory, queued requests, cache pressure and failed requests.

## Worked case

At a fixed workload, deployment A completes 10 requests per second and deployment B completes 14. The service target requires a first token within 500 ms and a completed response within five seconds. A meets both targets for 9 requests per second, and B for 8. If the application needs those targets, A serves more acceptable work even though B completes more total work.

| Symptom | Where to look first |
|---|---|
| First-token time rises while streaming speed stays stable | Queueing, prompt length, cache misses and prefill scheduling |
| Streaming slows for long contexts | KV-cache bandwidth, competing decode batches and prefill interference |
| Admission failures rise after enabling longer contexts | KV memory per token, reserved space, request length distribution and active sequences |
| Spend rises with the same request rate | Output length, retries, parallel replicas, idle capacity and acceptance rate |

Calculate cost per acceptable request using total billed resources divided by successful requests that meet your service targets. If two workers cost $8 per hour together and finish 7,200 acceptable requests in that hour, the accelerator cost is about $0.0011 per acceptable request, before other costs.

## Benchmark protocol

Compare deployments at the same arrival pattern, prompt and output length distributions, decoding settings and quality requirement. Include warm and cold cache runs and report how many requests satisfy the targets. Change one setting at a time when you need attribution. Preserve the baseline configuration so you can reproduce the comparison or roll back. [vLLM scheduling and cache](../serving/vllm-inference.md)
