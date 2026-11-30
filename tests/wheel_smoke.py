"""Build-independent smoke test of an ordinary wheel install in a fresh venv.

Run after: python -m pip wheel --no-deps --wheel-dir dist .
No optional dependencies or source checkout imports are used by the installed package.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "examples" / "sample_traces"


def main(wheel_dir):
    wheels = sorted(Path(wheel_dir).resolve().glob("tensorpath_local-*.whl"))
    if len(wheels) != 1:
        raise SystemExit("Expected exactly one TensorPath wheel")
    with tempfile.TemporaryDirectory(prefix="tensorpath-wheel-") as tmp:
        work = Path(tmp)
        env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        venv.EnvBuilder(with_pip=True).create(work / "venv")
        scripts = work / "venv" / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        cli = scripts / ("tensorpath.exe" if os.name == "nt" else "tensorpath")
        subprocess.run([str(python), "-I", "-m", "pip", "install", "--no-deps", str(wheels[0])],
                       cwd=work, env=env, check=True)
        check = """
import importlib.metadata as md
from importlib.resources import files
from pathlib import Path
import sys
import tensorpath, tensorpath.server
from tensorpath.analyzer import Analyzer
from tensorpath.setup import skill_sources
from tensorpath.store import TraceStore
assert tensorpath.__version__ == md.version('tensorpath-local') == '0.3.0'
assert Path(tensorpath.__file__).is_relative_to(Path(sys.prefix))
assert 'torch' not in sys.modules
assert len(skill_sources()) == 11
assert files('tensorpath_skills').joinpath('tensorpath-trace-operators', 'SKILL.md').is_file()
assert files('tensorpath').joinpath('web', 'explorer.html').is_file()
a = Analyzer(TraceStore(sys.argv[1]))
assert a.trace_operators('healthy')['coverage']['status'] == 'not_captured'
assert a.trace_operators('operator_forward')['total'] > 0
assert a.tensor_dataflow('operator_forward')['total'] > 0
assert 'torch' not in sys.modules
"""
        subprocess.run([str(python), "-I", "-c", check, str(SAMPLES)], cwd=work, env=env, check=True)
        subprocess.run([str(cli), "--root", str(SAMPLES), "visualize", "operator_forward",
                        "--include", "healthy", "--output", str(work / "explorer.html")],
                       cwd=work, env=env, check=True)
        assert (work / "explorer.html").is_file()
    print("Wheel smoke: PASS (ordinary install, no torch, 11 skills, v1/v2 queries, packaged Explorer)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", default="dist")
    args = parser.parse_args()
    main(args.wheel_dir)
