# Toxic Comment Detection with Qwen2.5-1.5B-Instruct

Final project for the Data Science and AI Project course (Applied AI with Hugging Face).

Authors: Tarim Najmul Haque (24224561) and Wasik Jawad (24224562)

## Project description

Online comments can be rude or hateful, and nobody can read all of them by hand. In this project we test if a small, ready-made language model can find toxic comments without any extra training. For each comment the model is asked to answer TOXIC or NON-TOXIC. Its answers are compared with the labels from human reviewers, and we measure accuracy, precision, recall and F1-score. We also look at examples of right and wrong answers.

## Dataset information

- **Name:** Civil Comments, [google/civil_comments](https://huggingface.co/datasets/google/civil_comments) on Hugging Face (source of the data)
- **Content:** online comments with human toxicity scores between 0 and 1. The columns are `text`, `toxicity`, `severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack` and `sexual_explicit`.
- **Size (from the dataset card):** 1,804,874 train, 97,320 validation and 97,320 test comments.
- **License:** CC0 1.0
- **How we use it:** only the test split (96,803 comments after cleaning). A comment with `toxicity >= 0.5` is labeled toxic. We test the model on a balanced random sample of 250 toxic and 250 non-toxic comments (seed 42).
- **Access:** the dataset is not stored in this repository. The notebook downloads it automatically with `load_dataset("google/civil_comments", split="test")`. No account is needed.

## Model

- **Name:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Type:** instruction-tuned text-generation model, about 1.54 billion parameters, Apache-2.0 license
- **How we use it:** zero-shot prompting with greedy decoding. We do not train or fine-tune it.
- **Download:** automatic with `AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")` (about 3 GB)

## Repository structure

```
final-project/
├── README.md
├── requirements.txt
├── report.pdf
├── notebook/
│   └── project.ipynb
└── results/
    ├── evaluation.csv
    ├── representative_examples.csv
    └── figures/
        ├── fig1_class_distribution.png
        ├── fig2_toxicity_scores.png
        ├── fig3_comment_length.png
        ├── fig4_toxicity_types.png
        └── fig5_confusion_matrix.png
```

- `notebook/project.ipynb` is the working notebook (a Google Colab slide-show), saved with its outputs.
- `report.pdf` is a 5-page report with the full summary of the work.
- `results/` has the metrics, the example outputs and the figures from our run.

## How to run

1. Open [Google Colab](https://colab.research.google.com), choose File, Upload notebook, and select `notebook/project.ipynb` (or use File, Open notebook, GitHub tab, and paste the link of this repository).
2. Choose Runtime, Change runtime type, T4 GPU. The notebook also works on CPU but it is much slower.
3. Choose Runtime, Run all. The first code cell installs the libraries (see `requirements.txt`). To run on your own computer instead, use `pip install -r requirements.txt` and open the notebook with Jupyter.
4. Wait a few minutes. The model download is about 3 GB, and the 500 comments took 35 seconds on a Colab GPU. The notebook creates a `results/` folder with the figures and the tables.

The model uses greedy decoding, so the answers are always the same on the same hardware.

## Results

Test on 500 comments (250 toxic and 250 non-toxic):

| Metric | Value |
|---|---|
| Accuracy | 0.662 (baseline 0.50) |
| Precision (toxic) | 0.641 |
| Recall (toxic) | 0.736 |
| F1-score (toxic) | 0.685 |
| Toxic comments found / missed | 184 / 66 |
| Normal comments called toxic (false alarms) | 103 |

The model is clearly better than guessing, but it is too strict: it calls many normal comments toxic and it misses toxicity that has no clear bad words. It could be a first filter, but not a replacement for a human moderator. More details, the example outputs and the discussion are in `report.pdf` and in the notebook.

## Technical difficulties and limitations

- Bigger models (7B) can run out of memory on the free Colab GPU, so we used a 1.5B model.
- Only 500 comments were tested because of time. The full test split has more than 97,000.
- The real data has only about 8% toxic comments. The balanced sample is fair for both classes, but it does not show how the model behaves on a normal stream of comments.
- The labels come from human reviewers who sometimes disagree, and the 0.5 cut-off is our choice.
- The comments are in English and look like they come from news websites, so the results may not be the same for other platforms.
- The model may not always answer in the expected format. Unreadable answers would count as non-toxic. In our run there were none.

## Use of AI tools

We used an AI assistant (Claude) to help write and debug the code and to help draft the text. We ran the notebook ourselves in Google Colab, checked the outputs, and we can explain how the code works.
