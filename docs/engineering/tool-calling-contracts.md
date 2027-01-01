# Tool calling contracts and structured outputs

A tool call is a proposal from the model to run a named operation with arguments. The application validates the proposal, checks authorization and executes it. The result becomes input to the next model step.

~~~mermaid
flowchart TD
    A["User request"] --> B["Model proposes a call"]
    B --> C{"Schema and business rules pass?"}
    C -->|"No"| D["Ask for missing information or return a clear error"]
    C -->|"Yes"| E{"Operation authorized?"}
    E -->|"No"| D
    E -->|"Yes"| F["Run bounded tool operation"]
    F --> G["Return result or typed error"]
    G --> H["Explain the outcome"]
~~~

## Worked case

For an order-status assistant, define a read-only operation that accepts one order ID. After validation, the service checks whether the signed-in account can read that order. A structurally valid ID can still reference the wrong account. If the user supplies two candidate order IDs, ask which one they want checked. If the lookup times out, report that status rather than inventing a shipping update.

| Layer | Check |
|---|---|
| Syntax | The reply parses as JSON. |
| Schema | The operation is known and the required argument has the expected type and shape. |
| Business rules | The argument matches the request and the operation is appropriate in the current state. |
| Authorization | The application grants the signed-in identity access to this resource. |
| Execution | Timeouts, retries, duplicate calls and service errors have defined behavior. |
| Final reply | The answer accurately describes the tool result and its limitations. |

For actions that change state, use application-side confirmation where the workflow requires it, and idempotency keys where a retry could repeat an action. Set a budget for tool calls and retry only failures your service classifies as retryable.

## Evaluate the full path

Keep separate rates for parsing, schema validity, correct decision to call, argument accuracy, successful execution and factual final answer. Include requests that need clarification and responses where the tool correctly reports failure. Track latency and duplicates under retry. If syntax passes but task success stays poor, use examples that isolate tool choice and argument grounding before changing the model. [Supervised fine-tuning](../training/supervised-fine-tuning.md)
