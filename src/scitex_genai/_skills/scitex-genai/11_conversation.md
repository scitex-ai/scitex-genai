---
tags: [scitex-genai-conversation, scitex-genai, conversation, history, fallback]
description: |
  [TOPIC] Conversation continuity
  [DETAILS] Keep a conversation going across a model switch or a fallback:
  per-destination history budget in tokens, the newest turns that fit, one
  switch note for a newly chosen model, and only answered turns recorded.
---

# Conversation continuity

`scitex_genai.conversation` is provider-agnostic. Use it whenever a chat can
change models mid-conversation, or fall back to another destination while one
is down.

```python
from scitex_genai.conversation import Conversation, history_budget

convo = Conversation()
budget = history_budget(context_tokens=131072)      # 98304 tokens of history
msgs = convo.messages("Hello", chosen="Qwen4 · TSUBAME", budget_tokens=budget)
# ... send msgs, get answer ...
convo.record("Hello", answer, chosen="Qwen4 · TSUBAME")  # only after an answer
```

- **Budget** (`history_budget`): the entry's own `history_tokens`. Failing that, `context_tokens` minus 32768. Failing that, 3000, which suits a per-minute token limit such as Groq's 8000 TPM.
- **Fit** (`fit_history`): keeps the newest turns that fit, dropping the oldest first. A 131k model gets the whole conversation; a small budget gets the tail.
- **Switch** (`switch_note`): when the chosen model differs from the one that answered last, the request gets one system line: "The user switched the AI model to <label>; continue the conversation."
- **Fallback is not a switch.** Pass the user's *chosen* model and the *serving* destination's budget. The fallback trims to its own budget; the return sends everything again.
- **Failed sends** are not recorded, so they are neither history nor a change.

CLI:

```bash
scitex-genai-conversation fit --budget 3000 < turns.json
scitex-genai-conversation budget --context-tokens 131072
```
