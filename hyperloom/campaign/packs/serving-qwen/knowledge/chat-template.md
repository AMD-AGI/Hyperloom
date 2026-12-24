## The correctness check asks through the chat template

This pack is the serving template for a model that must be asked through its chat template (an instruct or thinking
model). Its correctness check, `validator/correctness.sh`, runs the smoke question and GSM8K 5-shot through
`/v1/chat/completions` with the chat template applied and the shots as turns. A raw completions prompt gets an end of
sequence from such a model, so GSM8K scores near zero that way; through the chat template it scores normally.

- `GSM8K_MIN` is the model's score through its chat template, less the subset's error.
- Everything else is the serving template's.
