# InspirationBot

A small writing companion built with GPT-2: start a sentence, choose a genre, and generate a few possible continuations. The original 2020 tutorial walked through preparing book summaries, fine-tuning a model, and building a web interface. This refresh makes those steps runnable from the repository as well as from notebooks.

Generation runs on your own machine or Colab runtime. No paid inference service, API key, or ngrok account is needed. The first run downloads the public GPT-2 weights; a saved local checkpoint can run without contacting an inference service.

## Try the interface

Use Python 3.10 or later. From this repository:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m inspirationbot.app
```

Open **http://127.0.0.1:5000**. Enter a prompt and choose one to three suggestions. The model loads on the first request and stays loaded for later requests. A CPU works; a GPU can make generation and training faster. The initial GPT-2 download is roughly 500 MB.

Without a trained checkpoint, the app clearly identifies itself as a **base GPT-2 preview** and disables genre selection. To use genre control, follow the tutorial below or supply your existing model:

```bash
python -m inspirationbot.app --model models/genre-model
```

Checkpoints from the original tutorial are also recognized when their tokenizer contains the genre markers. A short training trial checks that the software works; it does not produce a well-trained genre model.

## Follow the tutorial

The updated notebooks use the same Python modules as the local commands. In Colab, they save data and models in an `inspirationbot-refresh` folder in your Drive so work can continue across sessions. Run the setup cells before the rest of each notebook.

| Step | Notebook | Open in Colab |
| --- | --- | --- |
| Prepare genre-tagged summaries | [Part 1](notebooks/01_create_dataset.ipynb) | [Run Part 1](https://colab.research.google.com/github/jaelle/inspirationbot/blob/main/notebooks/01_create_dataset.ipynb) |
| Fine-tune and save GPT-2 | [Part 2](notebooks/02_finetune_model.ipynb) | [Run Part 2](https://colab.research.google.com/github/jaelle/inspirationbot/blob/main/notebooks/02_finetune_model.ipynb) |
| Use the web interface | [Part 3](notebooks/03_web_interface.ipynb) | [Run Part 3](https://colab.research.google.com/github/jaelle/inspirationbot/blob/main/notebooks/03_web_interface.ipynb) |

Part 3 uses Colab’s embedded port proxy rather than a public ngrok tunnel. The app is available while that runtime and server are running.

You can also complete the pipeline locally:

```bash
python -m inspirationbot.data --output data/genres
python -m inspirationbot.train --data data/genres --output models/genre-model
python -m inspirationbot.app --model models/genre-model
```

Data preparation downloads the approximately 17 MB CMU archive, selects the ten most common genres excluding Fiction and Novel, and writes tagged training/validation records. Each book stays in one partition, including when it belongs to multiple genres. A source checksum and preparation settings are recorded in `dataset.json`.

Training adds genre markers and an end-of-summary token, then saves weights, tokenizer, available genres, and training metadata together. The default is one epoch, batch size 2, and a 128-token limit per summary. Change these using `--epochs`, `--batch-size`, and `--block-size`. A useful training run is best done on a GPU; runtime depends on hardware and settings.

For a short pipeline check, use a separate output directory:

```bash
python -m inspirationbot.train --data data/genres --output models/trial --max-steps 2
```

Existing nonempty output directories are preserved. Choose a new path for a new dataset or model experiment. Do not assume a trial checkpoint provides meaningful genre control.

## Data and model sources

The [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html), by David Bamman and Noah Smith, contains Wikipedia-derived summaries and is distributed under CC BY-SA. Preserve its attribution and license when redistributing data. The base model is [GPT-2](https://huggingface.co/openai-community/gpt2).

Generated text can be biased, inaccurate, repetitive, or similar to existing writing. InspirationBot supplies material to edit; it does not establish originality or factual accuracy.

## How the repository works

- `inspirationbot/data.py` downloads and prepares the dataset using Python’s standard library.
- `inspirationbot/train.py` fine-tunes GPT-2 with PyTorch and Transformers.
- `inspirationbot/model.py` loads a checkpoint once, applies genre markers when available, and generates continuations.
- `inspirationbot/app.py`, `templates/`, and `static/` provide the local Flask interface.
- `notebooks/` provides the three guided versions of this workflow.

Data and model weights stay outside version control. Training, generation, and serving are explicit commands; importing the package does not start them. The local server binds to `127.0.0.1` and is intended for personal use, rather than public production hosting.

## Development and validation

```bash
python -m unittest discover -s tests -v
```

Tests cover exact genre matching and book-level splits, preserved outputs, form validation, one-result rendering, selected genres, escaped prompts, recoverable model errors, and notebook code syntax. They do not download or train models.

The refresh was also checked with the real CMU dataset, a two-step GPT-2 training run on a small data slice, checkpoint reload, real one/three-result generation, and the browser interface at desktop and 390px widths. Tested with Python 3.12.3, Flask 3.1.3, Transformers 5.5.0, and PyTorch 2.10.0. The Colab-specific Drive authentication and embedded-proxy steps have not been tested in a live Colab session; their local equivalents and shared modules have been exercised. No complete model-training run or writing-quality evaluation is claimed.

## Original tutorial

The original shared Colab notebooks are preserved as historical references; their dependencies and ngrok instructions are outdated:

- [Part 1: Create the Dataset](https://colab.research.google.com/drive/1wgDqzFSf-G3Z9-VbmJ6rouXtjY181ej8)
- [Part 2: Finetune the Model](https://colab.research.google.com/drive/1wwTlUoxg-Y7eFLuy1DrzYT3IEcqInROo)
- [Part 3: Create a Web Interface](https://colab.research.google.com/drive/1Ig3fq6Kna4dh_ncFgbZjFn9ouFpwkwvr)

Resources that helped shape the original tutorial include [Creative Writing with GPT-2](https://colab.research.google.com/drive/1sNtF6Z9U_fXIIZHfJqpZVr_-vh3Ki8GN#scrollTo=kkW9GVWGb07F), [Generating Language Models for Dialects](https://colab.research.google.com/drive/1fXFH7g4nfbxBo42icI4ZMy-0TAGAxc2i), and [the minimal stylesheet](https://chr15m.github.io/minimal-stylesheet/).
