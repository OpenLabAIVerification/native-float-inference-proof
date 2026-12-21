# FASR inference guide

**DEV (`0xF7`): private weights, not masked.** Private proving is [on hold](ARCHITECTURE.md#host-memory). This is a source package, not a deployment.

The registered check asks one question: for these prompt IDs and this registered model, is the observed token the greedy next token on FASR's FP8 engine? The Llama 3.2 1B Instruct profile takes one sequence of 4,096 input tokens through 16 layers. It checks one output token, not a generated conversation.

- [Architecture](ARCHITECTURE.md): how the owner and client code meet, and where host memory needs attention.
- [Inputs and limits](specs/README.md): what each CPU program reads, writes and checks.
- [Source map](specs/active_legacy_future_map.md): which paths apply to F7, which are older, and what remains open.

## Operator steps

The CPU entry points are `scripts/build.sh --cpu` and `scripts/verify_registered.py`. The registration, trusted pins, prompt IDs, observed token and inference proof must come from outside the package.

```mermaid
flowchart TD
    A["Pin the registration before the request"] --> B["Keep the prompt IDs and observed token"]
    B --> C["Build the local expectation and model record"]
    C --> D["Check the supplied proof against both files"]
    D --> E{"Successful exit and bound F7 verdict?"}
    E -->|Yes| F["Accept for DEV only"]
    E -->|No| G["Keep the token unverified"]
```

There is no operator wrapper for private proving.
