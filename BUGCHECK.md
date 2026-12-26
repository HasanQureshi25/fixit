# Bug check

## Data
- [ ] No test case (or near copy) appears in training data
- [ ] Code indentation is preserved
- [ ] No HTML tags left in examples
- [ ] Long tracebacks keep their last lines

## Model and app
- [ ] Answers follow the three-part format
- [ ] Answers stop properly, with no repetition
- [ ] Empty or very long input is handled
- [ ] Code with no error does not get an invented bug

## Common errors
| Problem | Fix |
|---|---|
| CUDA out of memory | Close other apps, sequence length 512, then use 0.8B |
| CUDA not available | Update the NVIDIA driver, reinstall CUDA PyTorch |
| Loss is NaN | Lower learning rate to 5e-5, check for empty examples |
| Worse after export | Check the chat template and stop token in Ollama |
