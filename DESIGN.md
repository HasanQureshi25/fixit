# Design

## Data sources
1. Stack Overflow: questions that contain a traceback and code, with an answer scoring 5 or more. The CSVs may need `encoding="latin-1"`. Convert HTML to text but keep code blocks.
2. Your own examples: take working code, break one thing, run it in the container, capture the real traceback, and pair it with the correct fix.

Aim for 5,000 to 10,000 examples, about half from each source. Remove duplicates. Rewrite or drop answers that do not fit the output format.

## Error types to cover
SyntaxError, IndentationError, NameError, TypeError, ValueError, IndexError, KeyError, AttributeError, ImportError, ZeroDivisionError

## Output format
```
Cause: one sentence
Explanation: 2 to 4 simple sentences
Fixed code: a code block
```

## Starting settings
| Setting | Value |
|---|---|
| Base model | Qwen3.5-2B (fallback: 0.8B) |
| Precision | bf16 LoRA, not 4-bit |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Max sequence length | 1024 |
| LoRA rank | 16 |
| Learning rate | 2e-4 |
| Epochs | 2 to 3 |
| Vision layers | off |

## Scoring
- Fix rate: the fixed code runs and passes the check for that case.
- Cause correct: judged by hand, yes or no.
Compare with the untuned model on the same 50 cases.

## UI
Two boxes (code, error), one button, one answer panel.
