"""Prepare CMU book summaries without pandas or duplicate-book split leakage."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile
from urllib.request import urlopen

DATASET_URL = 'https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz'
SOURCE_URL = 'https://www.cs.cmu.edu/~dbamman/booksummaries.html'


def genre_tag(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower().replace("'", '')).strip('_')


def read_books(source):
    with open(source, encoding='utf-8', newline='') as stream:
        rows = csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
        books = {}
        for row in rows:
            if len(row) != 7 or not row[0] or not row[6].strip():
                continue
            try:
                genres = list(dict.fromkeys(json.loads(row[5]).values()))
            except (ValueError, AttributeError, TypeError):
                continue
            if not genres or not all(isinstance(g, str) for g in genres):
                continue
            books.setdefault(row[0], {'book_id': row[0], 'summary': ' '.join(row[6].split()), 'genres': genres})
    return list(books.values())


def prepare(source, output, *, top_n=10, seed=1, validation_fraction=0.1):
    if top_n < 1 or not 0 < validation_fraction < 1:
        raise ValueError('Choose at least one genre and a validation fraction between zero and one.')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory is not empty. Choose a new directory to preserve existing data.')
    books = read_books(source)
    counts = Counter(g for b in books for g in b['genres'] if g not in {'Fiction', 'Novel'})
    selected = [g for g, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:top_n]]
    if len(set(genre_tag(g) for g in selected)) != len(selected):
        raise ValueError('Genre names produce duplicate tags.')
    eligible = [b for b in books if set(b['genres']).intersection(selected)]
    if len(eligible) < 2:
        raise ValueError('At least two books with a selected genre are needed.')
    random.Random(seed).shuffle(eligible)
    count = max(1, min(len(eligible)-1, round(len(eligible)*validation_fraction)))
    splits = {'validation': eligible[:count], 'train': eligible[count:]}
    output.mkdir(parents=True, exist_ok=True)
    rows_per_split = {}
    for split, entries in splits.items():
        rows_per_split[split] = 0
        with (output / (split+'.jsonl')).open('w', encoding='utf-8') as stream:
            for book in entries:
                for genre in selected:
                    if genre in book['genres']:
                        tag = genre_tag(genre)
                        record = {'book_id': book['book_id'], 'genre': tag, 'text': f'<{tag}_bos>'+book['summary']+'<eos>'}
                        stream.write(json.dumps(record, ensure_ascii=False)+'\n')
                        rows_per_split[split] += 1
    genres = {genre_tag(g): g for g in selected}
    (output/'genres.json').write_text(json.dumps(genres, indent=2)+'\n', encoding='utf-8')
    manifest = {'source': SOURCE_URL, 'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(), 'license': 'CC BY-SA (see source)', 'seed': seed, 'books': {s: len(b) for s,b in splits.items()}, 'rows': rows_per_split, 'genres': genres, 'split_unit': 'book_id'}
    (output/'dataset.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


def download(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Read the known member rather than extracting arbitrary archive paths.
    with urlopen(DATASET_URL, timeout=60) as response, tarfile.open(fileobj=response, mode='r|gz') as archive:
        for member in archive:
            if member.name == 'booksummaries/booksummaries.txt' and member.isfile():
                with archive.extractfile(member) as source, destination.open('wb') as target:
                    while chunk := source.read(1024*1024):
                        target.write(chunk)
                return destination
    raise ValueError('The CMU archive did not contain the expected summary file.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Existing booksummaries.txt; otherwise download from CMU.')
    parser.add_argument('--output', type=Path, default=Path('data/genres'))
    args = parser.parse_args()
    source = args.source or download(Path('data/raw/booksummaries.txt'))
    print(json.dumps(prepare(source, args.output), indent=2))


if __name__ == '__main__':
    main()
