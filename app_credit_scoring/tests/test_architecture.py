import ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_frontend_and_notebook_do_not_import_training_modules():
 for folder in [ROOT/'streamlit_app',ROOT/'notebooks']:
  for p in folder.rglob('*.py'):
   tree=ast.parse(p.read_text())
   for node in ast.walk(tree):
    if isinstance(node,ast.Import): names=[a.name for a in node.names]
    elif isinstance(node,ast.ImportFrom): names=[node.module or '']
    else: continue
    assert not any(n=='api' or n.startswith('api.') or n.startswith(('sklearn','lightgbm','xgboost','tensorflow')) for n in names),f"Forbidden import in {p}"
