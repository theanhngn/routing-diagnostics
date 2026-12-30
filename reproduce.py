"""Keep submitted tables intact. Every invocation gets an isolated output directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',choices=['prototype','transformer','replay','all'],default='replay')
    mode = parser.parse_args().study
    (ROOT/'runs').mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=mode+'-',dir=ROOT/'runs'))
    print(folder,flush=True)
    def run(script):
        subprocess.run([sys.executable,str(ROOT/script)],cwd=folder,check=True,
                       env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg'))
    def compare(files):
        for file in files:
            pd.testing.assert_frame_equal(pd.read_csv(ROOT/file),pd.read_csv(folder/file),
                                          rtol=1e-7,atol=1e-9)
    if mode in ['all','prototype']:
        for script in ['study.py','audit.py','report.py','figures.py']:
            run(script)
        compare(['results.csv','traces.csv','controls.csv','exclusive.csv','sensitivity.csv','votes.csv'])
    if mode in ['all','transformer']:
        run('pilot.py')
        run('collect.py')
        old = pd.read_csv(ROOT/'pilot.csv')
        new = pd.read_csv(folder/'pilot.csv')
        keys = ['seed','task','layer','head','method']
        diff = new.set_index(keys)-old.set_index(keys)
        assert not diff.isna().any().any() and (diff.n == 0).all()
        diff.to_csv(folder/'pilot_delta.csv')
        from gates import report
        os.chdir(folder)
        report(folder/'head_traces.csv.gz',ROOT/'pilot.csv')
        keys = ['seed','mode','rule','budget']
        def load(p):
            return pd.read_csv(p/'gates.csv').set_index(keys)
        (load(folder)-load(ROOT)).to_csv(folder/'gate_delta.csv')
    if mode in ['all','replay']:
        saved = folder/'replay'
        saved.mkdir()
        subprocess.run([sys.executable,str(ROOT/'gates.py')],cwd=saved,check=True)
        pd.testing.assert_frame_equal(pd.read_csv(saved/'gates.csv'),pd.read_csv(ROOT/'gates.csv'),
                                      rtol=1e-7,atol=1e-9)


if __name__ == '__main__':
    main()
