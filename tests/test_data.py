import csv
import json
from pathlib import Path
import tempfile
import unittest
from inspirationbot.data import prepare, genre_tag


class DatasetTests(unittest.TestCase):
    def test_exact_genres_and_book_level_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'books.txt'
            with source.open('w',newline='') as f:
                writer=csv.writer(f,delimiter='\t',quotechar=None,quoting=csv.QUOTE_NONE)
                for i in range(8):
                    writer.writerow([str(i),'freebase','Title','Author','2000',json.dumps({'a':'Science Fiction','b':'Mystery'}),'A test summary.'])
                writer.writerow(['99','f','T','A','2000','{bad','Invalid genre data.'])
            out=Path(tmp)/'prepared'
            manifest=prepare(source,out)
            records={split:[json.loads(line) for line in (out/(split+'.jsonl')).read_text().splitlines()] for split in ['train','validation']}
            train_ids={r['book_id'] for r in records['train']}; validation_ids={r['book_id'] for r in records['validation']}
            self.assertFalse(train_ids & validation_ids)
            self.assertEqual(len(train_ids|validation_ids),8)
            self.assertEqual(manifest['rows']['train']+manifest['rows']['validation'],16)
            self.assertTrue(all(r['text'].endswith('<eos>') for rows in records.values() for r in rows))
            other=Path(tmp)/'same-seed';prepare(source,other)
            self.assertEqual((out/'train.jsonl').read_text(),(other/'train.jsonl').read_text())
            with self.assertRaisesRegex(ValueError,'not empty'):prepare(source,out)

    def test_genre_tag(self):
        self.assertEqual(genre_tag("Children's literature"),'childrens_literature')
        self.assertEqual(genre_tag('Science Fiction'),'science_fiction')
