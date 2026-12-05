"""Check the final manuscript and package the reproducible research release."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

from pypdf import PdfReader

from model import ROOT


def source_paths():
    keep_suffixes={".md",".txt",".sh",".py",".wls",".wl",".nb",".json",".csv",".npz",".tex",".bib",".pdf",".png",".bbl"}
    for path in sorted(ROOT.rglob("*")):
        rel=path.relative_to(ROOT)
        if not path.is_file() or "tmp" in rel.parts or "__pycache__" in rel.parts:
            continue
        if rel.parts[0]=="logs":
            if path.name in {"experiments.log","verification.log","figures.log","wolfram.log"}:
                yield path
            continue
        if path.suffix in keep_suffixes:
            yield path


def main():
    pdf=ROOT/"paper/main.pdf"
    reader=PdfReader(pdf)
    pages=len(reader.pages)
    assert pages<=15,f"Paper has {pages} pages; maximum is 15"
    text="\n".join(page.extract_text() or "" for page in reader.pages)
    assert "??" not in text,"Unresolved reference visible in PDF"
    main_source=(ROOT/"paper/main.tex").read_text()
    figure_files=re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}",main_source)
    assert len(figure_files)>=3
    for name in figure_files:
        assert (ROOT/"paper"/name).is_file(),name
    log=(ROOT/"paper/main.log").read_text(errors="replace")
    assert not re.search(r"Overfull|undefined|^!",log,re.M),"LaTeX warnings/errors require review"
    bbl=(ROOT/"paper/main.bbl").read_text()
    keys=set()
    for group in re.findall(r"\\cite(?:t|p)?(?:\[[^]]*\])*\{([^}]+)\}",main_source):
        keys.update(group.split(","))
    for key in keys:
        assert re.search(r"\{"+re.escape(key)+r"\}",bbl),f"Missing bibliography entry {key}"
    verification=json.loads((ROOT/"results/verification.json").read_text())
    assert verification["all_passed"]
    summary=json.loads((ROOT/"results/summary.json").read_text())
    gaps=[v["relative_certified_gap"] for a in summary["optima"].values() for v in a.values()]
    assert max(gaps)<0.0025
    status=dict(manuscript_pages=pages,manuscript_figures=len(figure_files),
                bibliography_entries=len(keys),Python_verification_passed=True,
                verification_groups=verification["check_groups"],
                maximum_baseline_certified_relative_gap=max(gaps),
                original_release_Wolfram_executed=False,
                current_Wolfram_execution_record_present=(ROOT/"results/wolfram_verification.json").exists(),
                PDF_visual_review="Performed on rendered pages for original release; numerical build checks repeat automatically.",
                publication_status="Theoretical research draft; synthetic reference scenarios, no experimental validation.")
    (ROOT/"results/release_checks.json").write_text(json.dumps(status,indent=2)+"\n")
    paths=list(source_paths())
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.name!="file_hashes.json"}
    (ROOT/"results/file_hashes.json").write_text(json.dumps(hashes,indent=2)+"\n")
    paths=list(source_paths())
    out=ROOT.parent/"output"
    (out/"pdf").mkdir(parents=True,exist_ok=True)
    shutil.copy2(pdf,out/"pdf/optimal_encoding_paper_v1.pdf")
    with zipfile.ZipFile(out/"optimal_encoding_overleaf_v1.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            rel=p.relative_to(ROOT)
            if rel.parts[0]=="paper" and (p.suffix in {".tex",".bib",".bbl"} or "figures" in rel.parts):
                if p.name!="main.pdf":z.write(p,str(p.relative_to(ROOT/"paper")))
    with zipfile.ZipFile(out/"optimal_encoding_research_v1.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,"optimal_encoding/"+str(p.relative_to(ROOT)))
    print(json.dumps(status,indent=2))


if __name__=="__main__":main()
