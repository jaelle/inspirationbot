import ast
import json
from pathlib import Path
import unittest


class NotebookTests(unittest.TestCase):
    def test_notebook_code_compiles_and_outputs_are_clean(self):
        notebooks=list((Path(__file__).resolve().parents[1]/'notebooks').glob('*.ipynb'))
        self.assertEqual(len(notebooks),3)
        for path in notebooks:
            notebook=json.loads(path.read_text())
            for cell in notebook['cells']:
                if cell['cell_type']=='code':
                    ast.parse(''.join(cell['source']),filename=str(path))
                    self.assertEqual(cell['outputs'],[])
                    self.assertIsNone(cell['execution_count'])
