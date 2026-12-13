# InspirationBot

A three-part tutorial for building a genre-aware writing assistant with GPT-2. Start with a collection of book summaries, fine-tune a small language model, and give it a web interface where writers can explore possible continuations of a prompt.

Originally created in 2020, InspirationBot offers a manageable example of the whole process: preparing data, adapting a model, and making it usable. The updated notebooks use current PyTorch and Transformers APIs and share their implementation with the Python code in this repository.

## Start with the notebooks

Open Part 1 in Colab and run its cells in order, then continue through Parts 2 and 3. Each notebook includes setup instructions and explains the files it produces.

| Notebook | What you will do | Open in Colab |
| --- | --- | --- |
| [Part 1: Create the dataset](notebooks/01_create_dataset.ipynb) | Download book summaries, select genres, and prepare training and validation records. | [Open Part 1](https://colab.research.google.com/github/jaelle/inspirationbot/blob/main/notebooks/01_create_dataset.ipynb) |
| [Part 2: Fine-tune the model](notebooks/02_finetune_model.ipynb) | Add genre markers, fine-tune GPT-2, save your checkpoint, and try generating text. | [Open Part 2](https://colab.research.google.com/github/jaelle/inspirationbot/blob/main/notebooks/02_finetune_model.ipynb) |
| [Part 3: Build a web interface](notebooks/03_web_interface.ipynb) | Load your checkpoint into a simple interface for choosing a genre, entering a prompt, and copying suggestions. | [Open Part 3](https://colab.research.google.com/github/jaelle/inspirationbot/blob/main/notebooks/03_web_interface.ipynb) |

### Before you begin

- You will need a Google account to run the notebooks in Colab. Their setup mounts your Drive and saves work in an `inspirationbot-refresh` folder so you can continue across sessions.
- The dataset download is about 17 MB. The GPT-2 model has 124 million parameters and roughly 500 MB of weights; allow additional storage for your trained checkpoint.
- Data preparation does not need a GPU. A GPU is recommended for fine-tuning; training time depends on hardware and settings.
- There is no paid inference API or ngrok account to configure. Part 3 displays the interface inside your Colab runtime using its embedded port proxy. It runs while that runtime and server are active.

## What the tutorial teaches

**Preparing data.** Part 1 uses the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html) and selects the ten most common genres excluding the broad Fiction and Novel categories. A book can contribute to several genres, but all its records stay in the same partition to prevent overlap between training and validation. The output includes a source checksum and preparation settings.

**Conditioning a model.** Part 2 adds markers such as `<fantasy_bos>` and `<eos>` so GPT-2 can learn relationships between genres and summaries. It saves the model, tokenizer, genre list, and training metadata together. The notebook exposes batch size, training epochs, and summary length so you can experiment. A short trial checks the pipeline; meaningful genre control requires sufficient training and evaluation.

**Connecting a model to an interface.** Part 3 uses the saved checkpoint to generate one to three continuations. The app keeps the model loaded between requests, preserves the selected genre, and validates inputs. You can also explicitly choose an unmodified GPT-2 preview; genre selection is disabled in that mode.

## Use the same code locally

The notebooks call these modules rather than maintain a separate implementation:

| Module | Purpose |
| --- | --- |
| `inspirationbot/data.py` | Download and prepare summaries using Python’s standard library. |
| `inspirationbot/train.py` | Fine-tune GPT-2 with PyTorch and Transformers. |
| `inspirationbot/model.py` | Load a checkpoint and generate continuations. |
| `inspirationbot/app.py` | Connect generation to the Flask interface in `templates/` and `static/`. |

With Python 3.10 or later, create a virtual environment and install `requirements.txt`. From the repository directory:

```bash
python -m inspirationbot.data --output data/genres
python -m inspirationbot.train --data data/genres --output models/genre-model
python -m inspirationbot.app --model models/genre-model
```

The interface opens at **http://127.0.0.1:5000**. Training options are available with `python -m inspirationbot.train --help`. Existing nonempty output directories are preserved; choose a new path for another experiment. Datasets and model weights are excluded from Git.

## Sources and validation

The CMU dataset was created by David Bamman and Noah Smith from Wikipedia-derived summaries and is distributed under CC BY-SA. Preserve its attribution and license when redistributing data. The base model is [GPT-2](https://huggingface.co/openai-community/gpt2). Generated suggestions can be biased, inaccurate, repetitive, or similar to existing writing; they are material to edit.

The refresh was checked with real dataset preparation, a two-step GPT-2 training run on a small data slice, checkpoint reload, and real generation through the interface. Nine automated tests cover data preparation, form behavior, and notebook syntax:

```bash
python -m unittest discover -s tests -v
```

Tested with Python 3.12.3, Flask 3.1.3, Transformers 5.5.0, and PyTorch 2.10.0. The notebooks’ Colab-specific Drive login and embedded interface have not yet been tested in a live Colab session. A full training run and writing-quality evaluation are also outside this validation.

## Original tutorial

The original shared notebooks remain available for historical reference. Use the updated notebooks above for the refreshed workflow; the original dependencies and ngrok instructions are outdated.

- [Original Part 1](https://colab.research.google.com/drive/1wgDqzFSf-G3Z9-VbmJ6rouXtjY181ej8)
- [Original Part 2](https://colab.research.google.com/drive/1wwTlUoxg-Y7eFLuy1DrzYT3IEcqInROo)
- [Original Part 3](https://colab.research.google.com/drive/1Ig3fq6Kna4dh_ncFgbZjFn9ouFpwkwvr)

Resources that helped shape the original tutorial include [Creative Writing with GPT-2](https://colab.research.google.com/drive/1sNtF6Z9U_fXIIZHfJqpZVr_-vh3Ki8GN#scrollTo=kkW9GVWGb07F), [Generating Language Models for Dialects](https://colab.research.google.com/drive/1fXFH7g4nfbxBo42icI4ZMy-0TAGAxc2i), and [the minimal stylesheet](https://chr15m.github.io/minimal-stylesheet/).
