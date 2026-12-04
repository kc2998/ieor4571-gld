from pathlib import Path
import os, sys, json, tempfile
import nbformat
from nbclient import NotebookClient
root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='gld-kernel-') as temporary:
    kernels = Path(temporary) / 'kernels' / 'gld-project'
    kernels.mkdir(parents=True)
    (kernels / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'GLD Project', 'language': 'python'}))
    os.environ['JUPYTER_PATH'] = temporary + os.pathsep + os.environ.get('JUPYTER_PATH', '')
    path = root / '02_gld_arima_strategy.ipynb'
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=1800, kernel_name='gld-project',
                   resources={'metadata': {'path': str(root)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print('Executed and saved', path.name)
