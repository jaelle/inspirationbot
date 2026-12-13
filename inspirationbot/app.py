"""Serve InspirationBot locally; no public tunnel or account is required."""
import argparse
from pathlib import Path
import os
from flask import Flask, render_template, request
from .model import Generator

ROOT = Path(__file__).resolve().parent.parent


def create_app(generator=None, checkpoint=None):
    app = Flask(__name__, template_folder=str(ROOT/'templates'), static_folder=str(ROOT/'static'))
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
    engine = generator or Generator(checkpoint or os.environ.get('INSPIRATIONBOT_MODEL','openai-community/gpt2'))
    app.extensions['inspirationbot'] = engine

    @app.route('/', methods=['GET','POST'])
    def home():
        prompt, genre = 'Once upon a time', next(iter(engine.genres), '')
        length, count, results, error = 64, 3, [], None
        status = 200
        if request.method == 'POST':
            prompt = request.form.get('prompt','')
            genre = request.form.get('genre',genre)
            try:
                try:
                    length = int(request.form.get('length','64'))
                    count = int(request.form.get('num_sequences','3'))
                except ValueError:
                    raise ValueError('Use whole numbers for new tokens and suggestions.') from None
                if not prompt.strip() or len(prompt) > 2000:
                    raise ValueError('Enter a prompt between 1 and 2,000 characters.')
                if not 16 <= length <= 256: raise ValueError('Choose between 16 and 256 new tokens.')
                if not 1 <= count <= 3: raise ValueError('Choose between 1 and 3 suggestions.')
                if engine.genres and genre not in engine.genres: raise ValueError('Choose a genre available in this model.')
                results = engine.generate(prompt, genre=genre or None, max_new_tokens=length, num_sequences=count)
            except ValueError as exc:
                error, status = str(exc), 400
            except (OSError, RuntimeError) as exc:
                app.logger.exception('Could not load or run the configured model')
                error, status = 'The model could not run. Check the terminal for details, then verify the checkpoint path or first-download connection and try again.', 503
        return render_template('index.html', prompt=prompt, genre=genre, genres=engine.genres, length=length, count=count, results=results, error=error, model_description=engine.description), status

    @app.errorhandler(413)
    def too_large(_):
        return 'That request is too large. Return to the form and use a shorter prompt.', 413

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.environ.get('INSPIRATIONBOT_MODEL','openai-community/gpt2'))
    parser.add_argument('--port',type=int,default=5000)
    args = parser.parse_args()
    create_app(checkpoint=args.model).run(host='127.0.0.1',port=args.port,debug=False)


if __name__ == '__main__': main()
