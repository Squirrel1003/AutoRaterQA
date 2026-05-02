## Our work so far

![Project results poster](./Screenshot%202026-03-17%20at%206.33.21%E2%80%AFPM.png)

We built a pipeline for synthetic data generation and curated a 1070-example dataset of query, context, and reasoning pairs for context sufficiency classification. We then implemente a combination of prompt engineering and SFT with LoRA to create an accurate, low-cost AutoRater model using Qwen 3.5 9B. 90% accuracy on n=120 human validated test set at 50% reduced token cost. 

### `dataset_gen/`

This folder contains the synthetic data generation pipeline. 
### `sft/`

This folder contains the supervised fine-tuning pipeline used to adapt Qwen 3.5 9B with LoRA into a low-cost AutoRater model. It packages the training data, runs fine-tuning, and supports the evaluation setup we used to benchmark TPC and accuracy on test subset.
