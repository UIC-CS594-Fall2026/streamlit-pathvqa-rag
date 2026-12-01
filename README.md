# CS 594 Programming Project

Author: [Your Name]

## Project Description

This project uses the PathVQA dataset to evaluate vector search and retrieval-augmented question answering for pathology images. The application is written in Python and uses Streamlit. It uses local LLMs run through Ollama to generate image descriptions, create text embeddings, and generate answers. PLIP is used for pathology image and text embeddings, and FAISS is used for similarity search.

The PathVQA dataset rows contain an image, a question, and an answer. There are several question-answer pairs per image, hence having more rows than unique images. Descriptions are generated from the images using an Ollama vision model. Question-answer pairs are not sent to the description-generation model. The experiments run therefore evaluate generated descriptions rather than pre-existing descriptions.

## Implementation

### Step 1: Dataset Preparation

The downloader reads the splits from Hugging Face. Images are saved locally and grouped by image ID. Question-answer pairs associated with the same image are stored in one metadata record.

### Step 2: Image Descriptions

An Ollama vision model generates a description for each image. The description file is stored separately for each split.

### Step 3: Embeddings

Ollama generates text embeddings for the image descriptions. The default embedding model is `mxbai-embed-large:latest`. I chose this model because I already had it downloaded from another project.

PLIP (`vinid/plip`) generates image embeddings for the pathology images and text embeddings for question queries. The PLIP image embeddings have 512 dimensions. PLIP embeddings are generated in a separate process from FAISS indexing and search.

### Step 4: Vector Indexes

FAISS `IndexFlatIP` indexes are built from L2-normalized vectors. The description index stores Ollama embeddings. The PLIP index stores PLIP image embeddings. Inner product search on normalized vectors uses cosine similarity.

The application supports three retrieval modes:

- `description` searches the generated-description index
- `plip` searches the PLIP image index with a PLIP text embedding of the question
- `hybrid` combines the two similarity scores (described below)

The hybrid score is calculated as:

`alpha * description_similarity + (1 - alpha) * plip_similarity`

The validation experiments selected `alpha = 0.50`.

### Step 5: Query Answering and Image Search

The Streamlit page allows users to prompt with pathology questions, retrieves the top results, and sends their descriptions to an Ollama chat model. The assisted prompt treats retrieved descriptions as supplementary context and allows general pathology knowledge for conceptual questions. Retrieved descriptions may refer to related images rather than the exact image associated with the question.

Prompts such as `show me the pelvis` run text-to-image retrieval. The text is embedded with the selected retrieval method, and the application displays the matching PathVQA images, generated descriptions, and similarity scores.

Simple prompts not requiring retrieval are answered directly without running retrieval. Pathology-adjacent questions use the selected retrieval mode and the Ollama chat model.

## Dataset

The project uses the `flaviagiammarino/path-vqa` dataset from Hugging Face. It contains pathology images paired with visual question-answer pairs and is divided into training, validation, and test splits.

The downloaded dataset has 32,632 rows across the three splits. During preprocessing, records are grouped by image, and exact duplicate question-answer pairs associated with the same image are stored only once. This produces 29,835 unique image-question-answer pairs across 4,288 unique images.

| Split | Rows downloaded | Unique images | Question-answer pairs after deduplication |
|---|---:|---:|---:|
| Train | 19,654 | 2,599 | 17,995 |
| Validation | 6,259 | 832 | 5,729 |
| Test | 6,719 | 858 | 6,111 |
| Total | 32,632 | 4,288 | 29,835 |

For some reason, one image is in both the training and validation splits. Therefore, the split-level image counts add up to 4,289 records, while the combined collection contains 4,288 unique images. 

The question-answer pairs are used to form retrieval-evaluation queries and answer-generation evaluation examples. They are not included as documents in the vector indexes, sent to the image-description model, or supplied to the answer model as reference answers. Image descriptions are generated separately using the configured vision-language model and are used to build the retrieval index.

## Requirements

- Python 3.11 or newer
- Ollama
- The ability to run the following installation instructions

## Installation

Create and activate a virtual environment from the project directory.

Run

```bash
python -m venv .venv
```

and one of the following, based on your system

```bash
source .venv/bin/activate # MacOS/Linux
.venv\Scripts\Activate.ps1 # Windows PowerShell
```

Install a PyTorch build that supports the device you want to use (CPU, MPS, CUDA).
CUDA support has been added to the project but has not been tested (I'm on MacOS).

Install the remaining packages

```bash
pip install -r requirements.txt
```

Create the .env

```bash
cp .env.example .env
```

You likely want to change the values in the `.env` to use your preferred Ollama models.

Start Ollama and download the models you've chosen to use.
If you're using the default models, you can run the following to download them

```bash
ollama pull gemma3:4b
ollama pull mxbai-embed-large:latest
```

## Running the Program

### Step 0: Open Ollama

Simply open the Ollama app and leave it open.

### Step 1: Download the PathVQA dataset

Run

```bash
python scripts/download_pathvqa.py
```

### Step 2: Generate Descriptions

```bash
python scripts/generate_descriptions.py
```

### Step 3: Build the Description Index

```bash
python scripts/build_index.py
```

### Step 4: Build the PLIP Index

The device and batch sizes are set in `config.py`. It may be of interest to you to change these values.

```bash
python scripts/build_plip_index.py
```

### Step 5: Run the App

```bash
streamlit run app.py
```

In the app, you may set the following parameters:
- LLM Model
- Number of top results (k)
- Retreival mode
- PLIP query device (if retrieval mode is hybrid or plip)
- Description weight (if retreival mode is hybrid)

## Evaluation

### Question-to-Image Retrieval

`scripts/evaluate_retrieval.py` evaluates each question against the combined image catalog. It reports Recall@1, Recall@5, Recall@10, mean reciprocal rank (MRR), and median target rank.

Run the validation alpha sweep and test evaluation with

```bash
python scripts/evaluate_retrieval.py
```

The script runs the validation alpha sweep (0, 0.25, 0.50, 0.75, and 1.00) and the test evaluation with the selected weight of 0.50. It saves `reports/validation_retrieval.json` and `reports/final_test_retrieval.json`. It also exports the first 100 validation examples to `reports/validation_retrieval_examples.jsonl`. The run settings and batch sizes are defined at the top of the script and in `config.py`.

The retrieval evaluation on validation used all 5,729 questions. The test retrieval evaluation used all 6,111 questions.

Validation retrieval results:
- Description: Recall@1 0.768%, Recall@5 2.182%, Recall@10 3.212%, MRR 0.01772, median rank 1,413
- PLIP: Recall@1 0.244%, Recall@5 1.030%, Recall@10 1.588%, MRR 0.00899, median rank 1,465
- Hybrid at alpha 0.50: Recall@1 1.047%, Recall@5 2.601%, Recall@10 3.858%, MRR 0.02209, median rank 1,253

Test retrieval results:
- Description: Recall@1 0.998%, Recall@5 2.144%, Recall@10 3.109%, MRR 0.01850, median rank 1,314
- PLIP: Recall@1 0.164%, Recall@5 0.540%, Recall@10 1.145%, MRR 0.00663, median rank 1,523
- Hybrid at alpha 0.50: Recall@1 0.965%, Recall@5 2.307%, Recall@10 3.256%, MRR 0.01976, median rank 1,159

The validation sweep tested description weights of 0, 0.25, 0.50, 0.75, and 1.00. Alpha 0.50 had the highest validation Recall@1, Recall@5, Recall@10, and MRR among the tested weights. The test result was run with the selected weight.

### Question Answering

`scripts/evaluate_answers.py` reports exact match, token F1, and yes/no accuracy. The available modes are:

- `none`: question-only baseline without retrieved descriptions
- `description`: retrieval using Ollama description embeddings
- `plip`: retrieval using PLIP image and text embeddings
- `hybrid`: retrieval using the weighted description and PLIP scores
- `target_description`: oracle diagnostic that supplies the generated description for the image paired with the question. This mode is not a retrieval method and is not used by the application

The final answer evaluation used the assisted prompt and the `gemma3:4b` chat model. Validation results used 300 randomly sampled questions with seed 123. Test results used 500 randomly sampled questions with seed 2026. All methods in each comparison used the same questions.

Run the configured final test evaluation:

```bash
python scripts/evaluate_answers.py
```

The script runs the no-RAG baseline, hybrid RAG, and target-description oracle using 500 randomly sampled test questions with seed 2026. The prediction files and individual summaries are saved under `reports/`. The split, sample count, seed, prompt style, retrieval modes, and alpha are defined at the top of `scripts/evaluate_answers.py`. Change those constants to run a different experiment. To reproduce the validation answer experiment, set `SPLIT = 'validation'`, `LIMIT = 300`, and `SEED = 123`, and update the summary paths in `MODE_RUNS`. If the sample settings change, update the input paths in `scripts/compare_answer_predictions.py` before running the paired comparison.

The comparison script checks that the methods use the same question indices and calculates question-level and image-cluster bootstrap confidence intervals. Run the paired comparison with

```bash
python scripts/compare_answer_predictions.py
```

It reads the three prediction files generated by `evaluate_answers.py` and writes `reports/final_test_answer_comparison.json`.

Validation answer results, 300 questions:

- No RAG: exact match 20.33%, token F1 0.2084, yes/no accuracy 38.85% (157 questions)
- Hybrid RAG: exact match 33.33%, token F1 0.3393, yes/no accuracy 63.69% (157 questions)
- Target description: exact match 30.67%, token F1 0.3141, yes/no accuracy 57.32% (157 questions)

Test answer results, 500 questions:

- No RAG: exact match 19.00%, token F1 0.1955, yes/no accuracy 32.29% (288 questions)
- Hybrid RAG: exact match 33.80%, token F1 0.3444, yes/no accuracy 58.68% (288 questions)
- Target description: exact match 30.20%, token F1 0.3186, yes/no accuracy 51.39% (288 questions)

For the test comparison, hybrid minus no-RAG paired improvements were:

- Token F1: +0.1489, image-cluster bootstrap 95% confidence interval [0.1110, 0.1867]
- Exact match: +0.1480, image-cluster bootstrap 95% confidence interval [0.1111, 0.1852]
- Yes/no accuracy: +0.2639, image-cluster bootstrap 95% confidence interval [0.2048, 0.3251]

The associated target image appeared in the hybrid top five for 2.6% of the 500 test questions. The answer-quality results show an improvement over the question-only baseline, but the aggregate metrics do not establish that every improved answer was supported by retrieved evidence.

## Known Limitations

- The downloaded dataset does not include image descriptions. The project generates descriptions from images, so the experiment does not evaluate retrieval over pre-existing captions
- The vision model can miss labels, markers, fine details, or tissue features. It can also include uncertain interpretations in a description
- Test retrieval is evaluated against an image catalog containing the test images. The evaluation does not measure generalization to unseen images
- Recall@10 is low for all methods. A semantically related retrieved image is not necessarily the image associated with the question
- Exact match and token F1 are lexical measures. They do not fully account for equivalent pathology terminology
- Answer evaluation uses a 500-question test sample rather than all 6,111 test questions
- The results depend on the Ollama models and prompt configuration
- The target-description mode uses the known image associated with a question and is only an oracle diagnostic

## Video Demonstration

Video: [Google Drive](https://drive.google.com/file/d/1RfYY08joTkGSpc9MN-8XHP1M-Hgvdb5C/view?usp=sharing)

## AI Usage

AI usage is documented in [AI_USAGE.md](AI_USAGE.md).

The disclosure was generated with ChatGPT using the following prompt:

```text
write an AI usage disclosure based on this conversation and the requirements below:

Every team must explicitly document its use of AI tools, including LLMs, during the project.
Create a separate file named AI_USAGE.md in your repository.
For each AI tool used, document:
• The tool and model used, if known.
• The specific tasks for which it was used.
• Which parts of the code or documentation, if any, were affected.
• How the generated suggestions were verified or modified.
Be specific. Statements such as “We used ChatGPT for coding” or “AI was used for debugging” are not sufficient. Explain what assistance was requested and where it was applied.
If no AI tools were used, explicitly state this in AI_USAGE.md.
```
---
Note: The codebase was linted and formatted with [Ruff](https://docs.astral.sh/ruff/). I highly recommend checking out Ruff and uv (though I didn't use uv in this project).