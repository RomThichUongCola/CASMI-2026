"""Build a Class-2 tail-safe candidate-union variant from a frozen notebook."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "EXPORTED FROZEN FINAL25"


CELL = r"""# [c2union] score the complete candidate union, then rerank only the tail
import glob as _c2u_glob
import json as _c2u_json
import os as _c2u_os
import sys as _c2u_sys

import numpy as _c2u_np
import pandas as _c2u_pd

if not isinstance(globals().get("GL_SCORES"), dict):
    GL_SCORES = {}
C2_UNION_SCORES = {}
try:
    def _c2u_find(name):
        hits = sorted(_c2u_glob.glob('/kaggle/input/**/' + name, recursive=True), key=len)
        if not hits:
            raise FileNotFoundError(name)
        return hits[0]

    def _c2u_identity(smiles):
        try:
            from rdkit import Chem
            molecule = Chem.MolFromSmiles(str(smiles))
            if molecule is not None:
                Chem.RemoveStereochemistry(molecule)
                key = Chem.MolToInchiKey(molecule)
                if key:
                    return key[:14]
        except Exception:
            pass
        return str(smiles) if smiles else None

    _payload = _c2u_json.loads(open('/kaggle/working/e004_candidate_inputs.json').read())
    _base_frame = _c2u_pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _base_values = {
        str(row.molecule_id): [x for x in str(row.smiles).split(';') if x]
        for row in _base_frame.itertuples(index=False)
    }
    def _c2u_candidates(mid):
        values = list(_base_values.get(mid, []))
        values.extend(list(_payload.get('prefusion', {}).get(mid, []) or []))
        values.extend(list(
            (_payload.get('engine2', {}).get(mid, {}) or {}).get('smiles', []) or []
        ))
        values.extend(list(
            (_payload.get('pubchem', {}).get(mid, {}) or {}).get('pc', []) or []
        ))
        values.extend(list(_payload.get('base_tail', {}).get(mid, []) or []))
        values.extend(list(_payload.get('fusion_overflow', {}).get(mid, []) or []))
        seen, out = set(), []
        for smiles in values:
            ident = _c2u_identity(smiles)
            if ident is None or ident in seen:
                continue
            seen.add(ident)
            out.append(str(smiles))
        return out

    _sub = _base_frame
    _active = set(_base_values)
    _features = _c2u_pd.read_parquet(
        '/kaggle/working/neural_candidate_features.parquet',
        columns=['molecule_id', 'library_max'],
    )
    _lib = {
        str(mid): float(value)
        for mid, value in _features.groupby('molecule_id', sort=False).library_max.max().items()
    }
    _want = sorted(
        mid for mid in _active
        if _lib.get(mid, 0.0) < float(globals().get('UNION_LIBRARY_TAU', 0.90))
    )
    _cands = {mid: _c2u_candidates(mid) for mid in _want}
    _cands = {mid: values for mid, values in _cands.items() if values}

    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

    def _c2u_rdkit_wheel(pkg):
        compatible = set(sys_tags())
        bundled = sorted(_c2u_glob.glob(_c2u_os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*')))
        external = sorted(_c2u_glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl*', recursive=True))
        for path in bundled + external:
            name = _c2u_os.path.basename(path).removesuffix('.ice')
            _, version, _, tags = parse_wheel_filename(name)
            if str(version) == '2025.3.6' and compatible.intersection(tags):
                return path
        raise FileNotFoundError('compatible rdkit 2025.3.6 wheel')

    def _c2u_preseed(pkg, site):
        import subprocess
        import shutil
        src = sorted(_c2u_glob.glob(_c2u_os.path.join(pkg, 'wheels', '*.whl.ice')))
        src += sorted(_c2u_glob.glob(_c2u_os.path.join(pkg, 'wheels', '*.whl')))
        keep = [p for p in src if not _c2u_os.path.basename(p).lower().startswith('rdkit')]
        keep += [_c2u_rdkit_wheel(pkg)]
        _c2u_os.makedirs(site, exist_ok=True)
        wheels = _c2u_os.path.join(site, '.wheels')
        _c2u_os.makedirs(wheels, exist_ok=True)
        paths = []
        for path in keep:
            dst = _c2u_os.path.join(wheels, _c2u_os.path.basename(path).removesuffix('.ice'))
            if not _c2u_os.path.exists(dst):
                shutil.copyfile(path, dst)
            paths.append(dst)
        subprocess.run(
            [_c2u_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
             '--no-compile', '--disable-pip-version-check', '--target', site] + paths,
            check=True,
        )
        with open(_c2u_os.path.join(site, '.ice_site_ok'), 'w') as handle:
            handle.write('\n'.join(_c2u_os.path.basename(path) for path in src))
        shutil.rmtree(wheels, ignore_errors=True)
        return site

    _ice_pkg = _c2u_os.path.dirname(_c2u_find('casmi26-iceberg/**/ice_runner.py'))
    _gl_pkg = _c2u_os.path.dirname(_c2u_find('casmi26-glacier/**/gl_runner.py'))
    _site = '/kaggle/working/c2u_site'
    _c2u_preseed(_ice_pkg, _site)
    _c2u_sys.path.append(_ice_pkg)
    import fuse as _c2u_ice_fuse
    _c2u_sys.path.append(_gl_pkg)
    import gl_fuse as _c2u_gl_fuse

    _test_path = None
    for candidate in (
        '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
        '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
    ):
        if _c2u_os.path.exists(candidate):
            _test_path = candidate
            break
    if _test_path is None:
        _test_path = _c2u_find('test.parquet')
    _te = _c2u_pd.read_parquet(_test_path)
    _te = _te[_te.molecule_id.astype(str).isin(set(_cands))]
    _items = _c2u_ice_fuse.build_ice_input(_te, _cands)
    _items = [
        dict(item, spectra=[s for s in item['spectra'] if s.get('adduct') == '[M+H]+'])
        for item in _items
    ]
    _items = [item for item in _items if item['spectra']]
    print('[c2union] GLACIER scoring', len(_items), 'molecules,',
          sum(len(item['cands']) for item in _items), 'candidates', flush=True)
    if _items:
        _scored = _c2u_gl_fuse.run_gl(
            _gl_pkg,
            _items,
            workdir='/kaggle/working/c2u_gl_work',
            device='cuda',
            budget_s=int(globals().get('UNION_GL_BUDGET', 5400)),
            site=_site,
            wheels=_c2u_os.path.join(_ice_pkg, 'wheels'),
            extra_args=['--any-rdkit'],
        )
        C2_UNION_SCORES = dict(_scored or {})
    _c2u_json.dump(
        {'scored_molecules': len(C2_UNION_SCORES),
         'scored_candidates': sum(len(v or {}) for v in C2_UNION_SCORES.values()),
         'requested_molecules': len(_items)},
        open('class2_union_glacier.json', 'w'),
        indent=1,
    )
    GL_SCORES.update(C2_UNION_SCORES)
except Exception as _c2u_exc:
    import traceback as _c2u_traceback
    _c2u_traceback.print_exc()
    print('[c2union] GLACIER failed; tail union will use available scores:', repr(_c2u_exc), flush=True)
"""


def build_variant(
    source: Path,
    output: Path,
    kernel_id: str,
    overlay: Path,
    *,
    commit_mode: str | None = None,
    union_library_tau: float | None = None,
    prelude_extra: str | None = None,
) -> None:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("output must not overlap the source tree")
    if output.exists():
        # Sentinels: never recursively delete a directory that is not a previous
        # variant build (env override could otherwise point at real work).
        if not (output / "kernel-metadata.json").is_file():
            raise ValueError(
                f"refusing to delete {output}: no kernel-metadata.json sentinel"
            )
        shutil.rmtree(output)
    shutil.copytree(source, output)
    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_code_file = str(metadata.get("code_file", "notebook.ipynb"))
    if Path(source_code_file).name != source_code_file:
        raise ValueError("kernel-metadata code_file must be a plain basename")
    source_notebook = output / source_code_file
    if not source_notebook.is_file():
        candidates = sorted(output.glob("*.ipynb"))
        if len(candidates) != 1:
            raise ValueError(f"cannot identify source notebook in {output}")
        source_notebook = candidates[0]
    notebook_path = output / "notebook.ipynb"
    if source_notebook != notebook_path:
        source_notebook.replace(notebook_path)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    joined = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    if joined.count(ANCHOR) != 1:
        raise ValueError(f"expected one {ANCHOR!r} anchor")
    if commit_mode is not None:
        if commit_mode not in {"fast", "smoke"}:
            raise ValueError("commit_mode must be 'fast' or 'smoke'")
        marker = "COMMIT_MODE = 'fast'"
        replacements = 0
        for cell in notebook["cells"]:
            text = "".join(cell.get("source", []))
            if marker not in text:
                continue
            replacements += text.count(marker)
            cell["source"] = text.replace(
                marker,
                f"COMMIT_MODE = {commit_mode!r}",
            ).splitlines(keepends=True)
        if replacements != 1:
            raise ValueError("expected exactly one fast commit marker")
    prelude = ""
    if union_library_tau is not None:
        union_library_tau = float(union_library_tau)
        if not math.isfinite(union_library_tau) or union_library_tau <= 0:
            raise ValueError("union_library_tau must be finite and positive")
        prelude = f"UNION_LIBRARY_TAU = {union_library_tau!r}\n"
    if prelude_extra:
        prelude += (
            prelude_extra if prelude_extra.endswith("\n") else prelude_extra + "\n"
        )
    cell_source = prelude + CELL + "\n" + Path(overlay).read_text(encoding="utf-8")
    compile(cell_source, str(overlay), "exec")
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": cell_source.splitlines(keepends=True),
        }
    )
    notebook_path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    metadata["id"] = kernel_id
    metadata.pop("id_no", None)
    metadata["title"] = kernel_id.split("/")[-1].replace("-", " ")
    metadata["code_file"] = "notebook.ipynb"
    # Do NOT mount a second RDKit wheel. The base notebook already installs
    # metric/rdkit-2026-3-3-wheel; adding alexchilton/rdkit-2025-3-6-cp313 on top
    # measured 0.480/0.475 against 0.487 for the unmodified notebook.
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    size = notebook_path.stat().st_size
    print(f"wrote {output} | {len(notebook['cells'])} cells | {size / 1e6:.2f} MB")


def main() -> None:
    source = Path(os.environ.get("C2U_SRC", ROOT / "kaggle/fork-479fch"))
    output = Path(os.environ.get("C2U_OUT", ROOT / "kaggle/fork-c2union"))
    kernel_id = os.environ.get("C2U_ID", "cngnguynhuuz/casmi26-fork-c2union")
    commit_mode = os.environ.get("C2U_COMMIT_MODE") or None
    union_library_tau = os.environ.get("C2U_UNION_LIBRARY_TAU") or None
    prelude_extra = os.environ.get("C2U_PRELUDE") or None
    overlay = (
        Path(__file__).resolve().parents[1] / "kaggle/overlays/class2_union_tail.py"
    )
    build_variant(
        source,
        output,
        kernel_id,
        overlay,
        commit_mode=commit_mode,
        union_library_tau=union_library_tau,
        prelude_extra=prelude_extra,
    )


if __name__ == "__main__":
    main()
