#!/usr/bin/env python3
"""Build the manuscript source without touching research data or experiments.

Needs TeX Live/latexmk and Poppler on PATH. Python standard library only.
This script has not been executed in the assistant environment; compilation
and visual review are explicit release gates, never assumed successes.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

SCIENTIFIC = [
    'main.tex', 'paper_content.tex', 'authors.tex', 'declarations.tex',
    'declarations_anonymous.tex', 'tables.tex', 'figures.tex',
    'diagram_architecture.tex', 'references.bib', 'supplement.tex',
    'titlepage.tex', 'main_anonymous.tex', 'main_reading.tex',
]
NOTES = ['README.md', 'PROVENANCE_AND_HISTORY.md',
         'COVER_LETTER_DRAFT.txt', 'highlights.txt']
FIGURES = ['FigTimeline', 'FigArchitecture', 'FigForecastJune',
           'FigForecastJuly', 'FigContrasts', 'FigCoverage',
           'FigControl', 'FigOperation']


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def run(command: list[str], cwd: Path, log: Path, timeout: int = 1800) -> str:
    print('Running:', ' '.join(map(str, command)), flush=True)
    result = subprocess.run(command, cwd=cwd, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout, check=False)
    log.write_text(result.stdout, encoding='utf-8')
    if result.returncode:
        print(result.stdout[-12000:], flush=True)
        raise RuntimeError(f'Command failed ({result.returncode}); see {log}')
    return result.stdout


def strip_comments(text: str) -> str:
    return re.sub(r'(?<!\\)%[^\n]*', '', text)


def structural_checks(source: Path) -> dict:
    for name in SCIENTIFIC + NOTES:
        if not (source / name).is_file():
            raise FileNotFoundError(f'Missing source: {source / name}')
    texts = {name: (source / name).read_text(encoding='utf-8')
             for name in SCIENTIFIC}
    bibkeys = re.findall(r'@\w+\s*\{\s*([^\s,]+)\s*,', texts['references.bib'])
    if len(bibkeys) != len(set(bibkeys)) or len(bibkeys) != 30:
        raise ValueError('Expected 30 unique bibliography entries')
    combined = '\n'.join(strip_comments(v) for k, v in texts.items()
                         if k.endswith('.tex'))
    cited = set()
    for group in re.findall(r'\\cite(?:p|t)?(?:\[[^\]]*\]){0,2}\{([^}]+)\}', combined):
        cited.update(x.strip() for x in group.split(','))
    if cited - set(bibkeys):
        raise ValueError(f'Undefined citation keys: {sorted(cited - set(bibkeys))}')
    labels = set(re.findall(r'\\label\{([^}]+)\}', combined))
    refs = set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}', combined))
    if refs - labels:
        raise ValueError(f'Undefined label names: {sorted(refs - labels)}')
    # This is a structural check, not a full TeX parser or scientific audit.
    for name, text in texts.items():
        if not name.endswith('.tex'):
            continue
        clean = strip_comments(text)
        stack = []
        for match in re.finditer(r'\\(begin|end)\{([^}]+)\}', clean):
            action, env = match.groups()
            if action == 'begin':
                stack.append(env)
            elif not stack or stack.pop() != env:
                raise ValueError(f'Environment nesting mismatch in {name}: {env}')
        if stack:
            raise ValueError(f'Unclosed environments in {name}: {stack}')
    highlights = [x.strip() for x in (source / 'highlights.txt').read_text().splitlines() if x.strip()]
    if not 3 <= len(highlights) <= 5 or any(len(x) > 85 for x in highlights):
        raise ValueError('Highlights must have 3--5 lines, each at most 85 characters')
    return {'bibliography_entries': len(bibkeys), 'cited_entries': len(cited),
            'unused_bibliography_keys': sorted(set(bibkeys) - cited),
            'labels_declared': len(labels), 'highlight_lengths': list(map(len, highlights)),
            'scope': 'structural source checks; not TeX compilation or numerical reanalysis'}


def compile_tex(directory: Path, stem: str, logs: Path) -> dict:
    command = ['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error',
               '-file-line-error', '-latexoption=-no-shell-escape', f'{stem}.tex']
    run(command, directory, logs / f'{directory.name}_{stem}_build.txt')
    pdf = directory / f'{stem}.pdf'
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise RuntimeError(f'No nonempty PDF produced for {stem}')
    log = (directory / f'{stem}.log').read_text(encoding='utf-8', errors='replace')
    bad = [line for line in log.splitlines()
           if ('undefined' in line.lower() or 'multiply defined' in line.lower())
           and ('Warning' in line or 'Reference' in line or 'Citation' in line)]
    if bad:
        raise RuntimeError(f'Unresolved references/citations for {stem}: {bad[:12]}')
    warnings = [line for line in log.splitlines()
                if 'Overfull \\' in line or 'Warning:' in line]
    return {'pdf': str(pdf), 'sha256': digest(pdf), 'bytes': pdf.stat().st_size,
            'warnings': warnings, 'compile_passed': True,
            'visual_review_completed': False}


def find_figure_bodies(source: Path) -> dict[str, list[str]]:
    result = {}
    pattern = re.compile(r'\\(?:new|renew)command\{\\(Fig\w+)\}\{%')
    for filename in ['figures.tex', 'diagram_architecture.tex']:
        text = (source / filename).read_text(encoding='utf-8')
        starts = list(pattern.finditer(text))
        for i, match in enumerate(starts):
            end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
            body = text[match.end():end]
            pictures = re.findall(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', body, flags=re.S)
            if not pictures:
                raise ValueError(f'No vector picture for {match.group(1)}')
            result[match.group(1)] = pictures
    if set(result) != set(FIGURES):
        raise ValueError(f'Unexpected figure set: {sorted(result)}')
    return result


def export_figures(source: Path, work: Path, logs: Path) -> list[Path]:
    bodies = find_figure_bodies(source)
    output = []
    for number, name in enumerate(FIGURES, 1):
        stem = f'figure_{number:02d}'
        pictures = '\n\\par\\medskip\n'.join(
            '\\resizebox{\\linewidth}{!}{%\n' + pic + '\n}'
            for pic in bodies[name])
        text = r'''\documentclass[border=3pt]{standalone}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage{amsmath,amssymb,graphicx,tikz,pgfplots}
\usetikzlibrary{arrows.meta,positioning,calc,fit}
\pgfplotsset{compat=1.18}
\newcommand{\wm}{\ensuremath{\mathrm{W\,m^{-2}}}}
\input{figures.tex}\input{diagram_architecture.tex}
\begin{document}\begin{minipage}{13cm}\centering
''' + pictures + '\n\\end{minipage}\\end{document}\n'
        (work / f'{stem}.tex').write_text(text, encoding='utf-8')
        compile_tex(work, stem, logs)
        output.append(work / f'{stem}.pdf')
    return output


def flat_zip(destination: Path, paths: list[Path]) -> None:
    names = [p.name for p in paths]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate basenames in flat source archive')
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths, key=lambda p: p.name):
            if path.suffix.lower() in {'.ttf', '.otf', '.woff', '.woff2'}:
                raise ValueError('Font redistribution is excluded')
            archive.write(path, path.name)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None or any('/' in n for n in archive.namelist()):
            raise RuntimeError('Flat archive integrity check failed')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out', type=Path, required=True,
                        help='New output parent, not an existing research-result directory')
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    if out == source or source.is_relative_to(out):
        raise ValueError('Output must not be the source folder or its ancestor')
    forbidden = {'v03_gpu', 'v06_external_gate', 'v07_visual_controls',
                 'v08_pv_bess', 'v11_temporal_confirmation',
                 'v11_1_temporal_confirmation', 'v13_temporal_pv_bess'}
    if any(part in forbidden for part in out.parts):
        raise ValueError('Do not write builds inside an experimental results directory')
    for command in ['latexmk', 'pdflatex', 'bibtex', 'kpsewhich', 'pdftoppm', 'pdftotext']:
        if not shutil.which(command):
            raise RuntimeError(f'Required executable not available: {command}')
    structural = structural_checks(source)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root = out / stamp
    root.mkdir(parents=True, exist_ok=False)
    logs = root / 'logs'; logs.mkdir()
    identified = root / 'identified'; identified.mkdir()
    anonymous = root / 'anonymous'; anonymous.mkdir()
    qa = root / 'qa'; qa.mkdir()
    report = {'source_directory': str(source), 'created_utc': stamp,
              'structural_checks': structural,
              'source_hashes': {name: digest(source / name) for name in SCIENTIFIC + NOTES},
              'compiled': {}, 'visual_review_completed': False,
              'release_status': 'building',
              'warning': 'Compilation is not visual page approval or target-journal acceptance.'}
    try:
        for name in SCIENTIFIC:
            shutil.copy2(source / name, identified / name)
        style_files = []
        for name in ['elsarticle.cls', 'elsarticle-num.bst']:
            located = subprocess.check_output(['kpsewhich', name], text=True).strip()
            if not located:
                raise RuntimeError(f'TeX package component missing: {name}')
            shutil.copy2(Path(located), identified / name)
            style_files.append(identified / name)
        for stem in ['main', 'main_reading', 'main_anonymous', 'supplement', 'titlepage']:
            report['compiled'][stem] = compile_tex(identified, stem, logs)
        figure_pdfs = export_figures(source, identified, logs)
        report['figures'] = [{'name': p.name, 'sha256': digest(p)} for p in figure_pdfs]
        # The anonymous source ZIP excludes identities even in uncompiled branches.
        for name in ['paper_content.tex', 'tables.tex', 'figures.tex',
                     'diagram_architecture.tex', 'references.bib', 'supplement.tex']:
            shutil.copy2(identified / name, anonymous / name)
        core = (identified / 'main.tex').read_text(encoding='utf-8')
        (anonymous / 'manuscript_core.tex').write_text(core, encoding='utf-8')
        (anonymous / 'main.tex').write_text('\\def\\AnonymousMode{1}\n\\input{manuscript_core.tex}\n', encoding='utf-8')
        shutil.copy2(source / 'declarations_anonymous.tex', anonymous / 'declarations.tex')
        for style in style_files:
            shutil.copy2(style, anonymous / style.name)
        for p in figure_pdfs:
            shutil.copy2(p, anonymous / p.name)
        report['compiled']['anonymous_sanitized'] = compile_tex(anonymous, 'main', logs)
        report['compiled']['anonymous_supplement'] = compile_tex(anonymous, 'supplement', logs)
        for name in ['main', 'main_reading', 'supplement', 'titlepage']:
            folder = qa / name; folder.mkdir()
            run(['pdftoppm', '-png', '-r', '110', str(identified / f'{name}.pdf'), str(folder / 'page')],
                root, logs / f'{name}_render.txt')
            run(['pdftotext', '-layout', str(identified / f'{name}.pdf'), str(root / f'{name}_extracted.txt')],
                root, logs / f'{name}_text.txt')
        folder = qa / 'anonymous'; folder.mkdir()
        run(['pdftoppm', '-png', '-r', '110', str(anonymous / 'main.pdf'), str(folder / 'page')],
            root, logs / 'anonymous_render.txt')
        for name in NOTES:
            shutil.copy2(source / name, root / name)
        identified_names = [name for name in SCIENTIFIC
                            if name not in {'declarations_anonymous.tex', 'main_anonymous.tex'}]
        identified_paths = [identified / name for name in identified_names]
        identified_paths += style_files + figure_pdfs + [identified / f'figure_{i:02d}.tex' for i in range(1, 9)]
        identified_paths += [identified / 'main.bbl', identified / 'main.pdf',
                             identified / 'supplement.pdf', identified / 'titlepage.pdf',
                             source / 'highlights.txt']
        flat_zip(root / 'E_SPIKE_X_Elsevier_Source_v15.zip', identified_paths)
        anonymous_paths = [p for p in anonymous.iterdir()
                           if p.suffix in {'.tex', '.bib', '.bbl', '.cls', '.bst', '.pdf'}]
        flat_zip(root / 'E_SPIKE_X_Elsevier_Anonymous_Source_v15.zip', anonymous_paths)
        report['release_status'] = 'compiled_visual_and_journal_review_required'
        report['source_archives'] = {p.name: digest(p) for p in root.glob('*.zip')}
        (root / 'BUILD_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        review = root / 'E_SPIKE_X_Author_Review_v15.zip'
        with zipfile.ZipFile(review, 'w', zipfile.ZIP_DEFLATED) as archive:
            for stem in ['main', 'main_reading', 'supplement', 'titlepage']:
                archive.write(identified / f'{stem}.pdf', f'{stem}.pdf')
            archive.write(anonymous / 'main.pdf', 'main_anonymous.pdf')
            for p in figure_pdfs:
                archive.write(p, p.name)
            for name in NOTES + ['BUILD_REPORT.json']:
                archive.write(root / name, name)
        print('BUILD_DIRECTORY=' + str(root), flush=True)
        for p in sorted(root.glob('*.zip')):
            print('DOWNLOAD_ZIP=' + str(p), flush=True)
        print('Compilation finished. Inspect every PDF/page before journal submission.', flush=True)
        print('No research data, weights, predictions or operational outputs were changed.', flush=True)
    except Exception as exc:
        report['release_status'] = 'failed_do_not_submit'
        report['error'] = repr(exc)
        (root / 'BUILD_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('Build failed. Source and diagnostics are preserved at:', root, flush=True)
        raise


if __name__ == '__main__':
    main()
