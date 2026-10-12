# fastPISA

[![CI](https://github.com/dzyla/fastPISA/actions/workflows/ci.yml/badge.svg)](https://github.com/dzyla/fastPISA/actions/workflows/ci.yml)
[![License: AGPL v3+](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)

Local, fast analysis of biomolecular interfaces. fastPISA is a Python
reimplementation of [PISA](https://www.ebi.ac.uk/pdbe/pisa/) (Krissinel &
Henrick 2007), calibrated numerically against the original engine, with a
**COCOMAPS 2.0** residue contact-map mode. It reads PDB(.gz) and mmCIF,
including AlphaFold and other predicted complexes, and writes
PDBe-PISA-shaped JSON.

- **Interface energetics:** buried area, solvation ΔG with its
  hydrophobic/polar split, stabilisation energy, P-value, CSS, hydrogen
  bonds, salt bridges and disulfides.
- **Contact maps:** residue–residue maps with COCOMAPS interaction classes
  (H-bond, salt bridge, π–π, cation–π, CH–π, van der Waals, …).
- **Crystals:** symmetry-mate (packing) interfaces from the space group, and
  prediction of the assemblies the crystal admits.
- **Predicted models:** filtering by PAE / ipTM or by pLDDT read from the
  B-factor column.

All three modes run one shared analysis core, so they always find the same
interfaces:

| Mode | Reports | Output |
|---|---|---|
| `combined` *(default)* | PISA energetics **and** the COCOMAPS contact map for every interface | PISA schema + `interface_contact_map` |
| `pisa` | Energetics, surfaces and bond lists only (fastest) | PDBe PISA `assembly.json` + `interfaces.json` |
| `cocomaps` | Residue contact map with atomic interaction classes | PISA schema + `interface_contact_map` |

---

## Agreement with original PISA, on 2,000 entries it never saw

2,000 PDB entries were drawn with a fresh seed from the calibration sampling
frame, excluding every entry that informed any fitted constant. fastPISA's
crystal mode was then compared interface by interface with original PISA's
own published output, matching on chain pair *and* relative crystal
transform.

| Blind benchmark, 2,000 entries, none in sample | |
|---|---|
| PISA interfaces found | **25,985 / 26,183 (99.24%)** |
| entries in which *every* interface was found | **99.0%** (of 1,998 with PISA data) |
| buried area, median relative error | **1.20%** (89.8% of interfaces within 5%) |
| solvation ΔG | **r 0.9927**, R² about the 1:1 line **0.985**, median error **0.151 kcal/mol** (91.3% within 1 kcal/mol) |
| analysis failures | **0** (2 of the 2,000 are absent from PISA's database) |
| runtime | median **3.4 s** per entry, 2.3 h for all 2,000 |

![Blind benchmark against original PISA: interface area, solvation energy, runtime](docs/figures/blind_benchmark_vs_pisa.png)

All 198 missed interfaces sit in 20 entries, and 112 of them are in five
entries deposited with **un-applied `MTRIX` non-crystallographic symmetry**
(icosahedral capsids 2ws9, 1ei7, 1qqp, 4ftb, 2zah). PISA builds those copies;
crystal mode expands only the `CRYST1` space group. Of the remaining 15
entries, 8 miss a single interface each.

The per-entry outcome is committed without coordinates (330 kB), so the
table and the figure re-derive from a fresh clone with no network and no
cache:

```bash
python examples/benchmark_vs_pisa.py --report   # the table above
pytest tests/test_blind_benchmark.py -q         # asserts it, and that the draw was blind
python examples/make_figures.py                 # every figure in this README
```

---

## Install

fastPISA is not on PyPI yet. Install from GitHub:

```bash
pip install "fastpisa[mmcif,fast] @ git+https://github.com/dzyla/fastPISA"
```

or from a clone, for development:

```bash
git clone https://github.com/dzyla/fastPISA && cd fastPISA
pip install -e ".[mmcif,fast]"
```

Python ≥ 3.10. `numpy` and `scipy` are the only hard dependencies. The
extras are `mmcif` (gemmi, for mmCIF input), `fast` (freesasa, about 5×
faster end to end), `dataframe` (pandas), `viz` (matplotlib) and `test`
(everything the offline test suite needs).

---

## Quick start

```python
import fastpisa

for interface in fastpisa.interfaces("complex.pdb"):      # largest first
    print(interface.label, round(interface.interface_area), interface.solvation_energy)
    for bond in interface.hydrogen_bonds:
        print("   ", bond.label)
```

```bash
fastpisa complex.cif -o out/                      # combined mode (default)
fastpisa 1acb.pdb --symmetry crystal -o out/      # include crystal packing interfaces
fastpisa model.cif --mode pisa --time --json-summary
```

`fastpisa` and `python -m fastpisa.cli` are the same command. Each run writes
`{pdb_id}-assembly{id}-interfaces.json` (per interface) and
`{pdb_id}-assembly{id}.json` (assembly totals).

---

## Accuracy in detail

### Calibration, cross-validated

The solvation model and the P-value and CSS scales were fitted on **674 PDB
entries / 6,915 interfaces / 119k interface residues**: a seeded random draw
of 400 entries from a stated sampling frame, de-duplicated at 30% sequence
identity, plus 36 legacy hand-picked entries. fastPISA uses PISA's own
conventions wherever they could be recovered: the NACCESS/Chothia surface
radii, per-element ion radii read off PISA's lone-ion surfaces, and a
per-atom-type solvation model fitted to PISA's per-residue solvation
energies. The per-bond energies were recovered exactly rather than fitted.
Every number below is from **grouped 10-fold cross-validation**, so no fold
is scored on an entry it was fitted on.

| vs original PISA | Polymer–polymer (n = 2,314) | All interfaces incl. ligands and ions (n = 6,915) |
|---|---|---|
| interface area | median rel. error **1.8%** | 3.4% (ligand pairs 6.0%) |
| per-residue buried area | median rel. error **1.75%** (119k residues) | — |
| solvation ΔG | **r 0.987**, R² about 1:1 **0.975**, median error **0.33 kcal/mol** | r 0.956, R² 0.914, median 0.76 |
| stabilisation energy | r 0.996 | — |
| hydrophobicity P-value | median error **0.060**, Spearman **0.88** | Spearman 0.38 |
| CSS | Spearman 0.75 | Spearman 0.64 |
| H-bond atom pairs | precision **0.958** / recall **0.952** against PISA's own list | — |
| salt-bridge atom pairs | precision 0.985 / recall 0.979 | — |
| disulfides | exact | — |

The scatter plots show the same data in-sample (the cross-validated numbers
are in the table):

![fastPISA vs PISA on the calibration set: area, solvation energy, P-value](docs/figures/energetics_vs_pisa.png)

![Per-residue buried area and solvation energy](docs/figures/residues_vs_pisa.png)

Every interface also carries the hydrophobic / polar split of ΔG
(`solvation_energy_apolar` is carbon and sulfur burial,
`solvation_energy_polar` the rest; they sum to `solvation_energy`). PISA has
no separate hydrophobic contact list; its hydrophobic term *is* this
favourable burial.

### Where it is weaker

Ligand and ion interfaces are less accurate than chain pairs. Sulfate,
phosphate, acetate, glycans, glycerol, halides and Ca²⁺ agree with PISA to
within about 1–6% in area. Transition metals with short coordination bonds
(Mg, Mn, Fe, and to a lesser extent Zn) are buried 12–35% more than PISA
buries them, and no radius, point density or neighbour rule we tested
reproduces PISA there. Nitrate, K⁺ and small alcohols are also poorly
reproduced (figure). Treat energies of those interfaces as indicative.

![Ligand interface area error by ligand type](docs/figures/ligand_area_by_type.png)

### Bonds and contact maps

Contact maps and bond lists come out of the same run. Below is the
barnase–barstar interface (1brs A+D): COCOMAPS-classified residue contacts
on the left, and on the right the H-bond and salt-bridge atom pairs,
cross-checked against PISA's own list for the same interface.

![1brs contact map and bonds](docs/figures/contact_map_1brs.png)

The contact maps were validated against the **COCOMAPS 2.0** standalone tool
(Zenodo `10.5281/zenodo.17390665`) run on the same inputs with
REDUCE-added hydrogens. The residue–residue map is **identical** on every
tested complex: protein–protein (1ktz, 30/30 pairs), antibody–antigen (1vfb,
28/28) and protein–DNA (1aay, 57/57), with identical interface residue sets
and COCOMAPS-convention salt bridges (including Lys/Arg to DNA phosphate)
matching per residue pair. The residual differences are in
hydrogen-dependent classes (COCOMAPS takes its H-bonds from HBPLUS) and are
pinned in `tests/test_vs_cocomaps2.py`.

---

## Crystal symmetry

For a deposited crystal structure, original PISA analyses the whole crystal,
and **60% of the interfaces it reports involve a symmetry mate**.
`--symmetry crystal` (or `symmetry="crystal"`) reproduces them: it expands
the asymmetric unit by its space group, keeps the copies that can bury
surface against it, and reports one interface per distinct crystal contact
with the operator that generates it.

```bash
fastpisa 1acb.pdb --pdb_id 1acb --symmetry crystal -o out/
```

Interfaces with a mate are labelled by the operator and cell, e.g.
`E + I[1_545]`.

| Matched on chain pair and crystal transform | entries | PISA polymer–polymer interfaces found | area, median error | ΔG Pearson |
|---|---|---|---|---|
| cached reference set | 37 | **566 / 566 (100%)** | 1.20% | 0.995 |
| blind random draw | 60 | **732 / 732 (100%)** | 1.16% | 0.991 |
| **blind benchmark** | **1,998** | **25,985 / 26,183 (99.24%)** | **1.20%** | **0.993** |

Both blind rows are fresh-seed draws over the sampling frame
(`fastpisa/reference/sampling.py`), disjoint from every calibration entry.
The option needs a usable cell and space group; without one it does nothing,
which is what a predicted model wants.

## Assembly prediction

`--predict-assemblies` enumerates the finite assemblies the crystal admits
and ranks them: the largest stable assembly first, then by dissociation
energy.

```bash
fastpisa 1acb.pdb --pdb_id 1acb --symmetry crystal --predict-assemblies -o out/
```

```python
res = fastpisa.analyze("1acb.pdb", symmetry="crystal", predict_assemblies=True)
res.assemblies[0]          # Assembly(rank=1, ..., mmsize=2, composition='EI', ...)
```

Candidates come from nested interface subsets in PISA's dissociation order,
not an exhaustive search, so exact agreement with PISA is not expected.
Against PISA's own published predictions (`multimers.pisa`) on the 37 cached
entries:

| | agreement | n |
|---|---|---|
| top assembly, stoichiometry (`mmsize`) | **79.4%** | 34 |
| top assembly, full composition | 41.2% | 34 |
| **author-deposited assembly** (PISA's `R350`) | **73.1%** | 26 |
| recall of PISA's assembly sizes | 88.8% | 34 |
| precision of the sizes we emit | 85.8% | 34 |
| PISA predicts nothing, and neither do we | 2 of 3 | 3 |

The denominators differ on purpose. PISA predicts no stable assembly for
1ay7, 1brs and 1gpw, so those are scored on their own terms: predicting a
stable assembly for barnase–barstar must cost something. Recall is reported
with precision because recall alone rises with the number of assemblies
emitted. Composition lags stoichiometry mostly because PISA's composition
string includes chain-bound hetero groups that `ligand_mode="separate"` keeps
as separate molecules (PISA `EI[SO4][ACE]` against our `EI`), a ligand
convention rather than a wrong assembly. Reproduce with
`python examples/validate_assemblies.py`.

Assembly `dissociation_energy` and `entropy` follow PISA's own relation,
ΔG_diss = −Σ(stabilisation energy over the interfaces cut) − TΔS, along the
cheapest dissociation pathway, with TΔS the rigid-body translational entropy
of the released bodies (one constant fitted to PISA). Against PISA's
assembly values (n = 20): entropy median error 0.90 kcal/mol (r 0.90),
ΔG_diss median error 1.9 kcal/mol, Spearman 0.98.

---

## Predicted models

AlphaFold-style models need no symmetry handling; the confidence of an
interface is the question. Per-residue **pLDDT** in the B-factor column
(written by AlphaFold, ColabFold, Protenix and others) needs no extra file:

```python
from fastpisa.api import PISAInterfaceAnalyzer

ana = PISAInterfaceAnalyzer("model.cif", mode="pisa")
ana.analyze()
ana.load_plddt()                     # read pLDDT from the B-factors
ana.model_plddt()                    # overall model confidence
ana.plddt_scores()                   # mean pLDDT per interface
ana.filter_by_plddt(min_plddt=70.0)  # keep confident interfaces
```

`load_plddt()` raises `ValueError` if the B-factors are constant. When the
predictor writes a `*_predicted_aligned_error.json` (PAE matrix plus
`iptm`/`ptm`), interfaces can be filtered on inter-chain PAE:

```python
ana.load_pae("model_predicted_aligned_error.json")
ana.pae_scores()                     # mean inter-residue PAE (Å) per interface
ana.filter_by_pae(max_pae=5.0)
ana.filter_by_iptm(min_iptm=0.8)     # drops every interface if ipTM < 0.8
```

CLI: `--min-plddt 70`, or `--pae model_..._error.json --min-pae 5.0 --min-iptm 0.8`.

---

## Python API

```python
import fastpisa

res = fastpisa.analyze("tests/data/1ktz.pdb", pdb_id="1ktz")
res
# <fastPISA 1ktz: 1 interface (combined mode)>
#   <Interface 1: A + B | area 497 A^2, dG -3.8 (apolar -9.8, polar +6.0), stab -9.0 kcal/mol,
#    P 0.47, CSS 0.27 | 9 H-bonds, 8 salt bridges, 0 SS>

iface = res.interface_between("A", "B")      # or res[0], or `for iface in res:`
iface.interface_area, iface.solvation_energy, iface.stabilization_energy
iface.solvation_energy_apolar, iface.solvation_energy_polar
iface.p_value, iface.css

for hb in iface.hydrogen_bonds:              # also .salt_bridges, .disulfides
    print(hb.label)                          # A:ARG25.NH1 -- B:GLU119.OE1  2.88 A
iface.bonds_dataframe()                      # pandas: both atoms, distance, type

iface.contact_map                            # COCOMAPS residue-residue map (list of dicts)
iface.contact_map_dataframe()
iface.interaction_population                 # {'hydrogen_bond': 6, 'salt_bridge': 6, ...}
iface.residues(side=1)                       # interface residues with ASA / BSA / ΔG

res.to_dataframe()                           # one row per interface
res.hot_spot_residues(top_n=10)              # residues burying the most area
res.write_json("out/")                       # PDBe-PISA-shaped JSON (+ contact maps)
res.analysis_provenance()                    # version, surface backend, options
```

For 1ktz's A–B interface original PISA reports area 493.4 Å², ΔG −4.3
kcal/mol, P-value 0.50, 9 H-bonds and 8 salt bridges; fastPISA gives 496.9
Å², −3.8 kcal/mol, 0.47, 9 and 8 on the same input.

Options go through the same call: `mode="pisa"`, `mode="cocomaps"`,
`symmetry="crystal"`, `predict_assemblies=True`, `ligand_mode="merge"` (a
chain's cofactors belong to the chain, the jsPISA-on-assembly convention),
`min_css=0.5`, `interface_cutoff`. `analyze()` returns a
`fastpisa.api.PISAInterfaceAnalyzer`; hold one directly to re-run with
different options or to load model confidence.

### Visualisation

```python
ana.write_pymol_script("iface.pml")              # interface residues coloured by buried area
ana.write_molstar_html("iface.html")             # self-contained Mol* viewer
ana.plot_contact_heatmap(1, out_path="cmap.png") # needs fastpisa[viz]
```

CLI: `--pymol-script out.pml`, `--molstar out.html`, `--heatmap cmap.png`,
and `--hotspots N` prints the N residues burying the most area.

### Batch analysis

```python
from fastpisa.batch import analyze_many, expand_inputs

files = expand_inputs("models/*.cif", "/path/to/a_directory")
for r in analyze_many(files, mode="pisa", n_jobs=4):
    print(r["path"], r["ok"], r["n_interfaces"], r["error"])
```

`analyze_many` returns one dict per input, in input order; a bad file never
aborts the batch. `examples/batch_analyze.py` is a complete command-line
version (`python examples/batch_analyze.py "results/**/*.cif" -o out.jsonl --n_jobs 4`).

### CLI options

| Flag | Meaning |
|---|---|
| `--mode {combined,pisa,cocomaps}` | analysis mode (default `combined`) |
| `--symmetry {none,crystal}` | add crystal packing interfaces with symmetry mates |
| `--predict-assemblies` | rank the assemblies the crystal admits |
| `--ligand-mode {separate,merge}` | each hetero group its own molecule (default, classic PISA), or merged into its chain |
| `--with-water` | include ordered water in the interface search (excluded by default) |
| `--min_css` | drop interfaces below a CSS threshold |
| `--probe_radius`, `--point_density`, `--interface_cutoff` | geometry parameters |
| `--pdb_id`, `-o/--output_dir` | output naming and location |
| `--time`, `--json-summary` | wall-clock time; compact JSON summary instead of the text report |

`fastpisa --help` lists the rest.

---

## Interface Explorer app

`app/streamlit_app.py` turns one or more complexes and a **chain-group
selection** (for example antigen vs antibody H+L) into what a paper needs
about the interface *between the groups*: buried surface per side and in
total, ΔG with its hydrophobic/polar split, bonds and contact classes,
epitope/paratope residue lists, publication figures (PNG/SVG, colour-blind
safe), a Mol\* 3D view, ChimeraX/PyMOL selections, Excel/CSV/JSON export and
Results/Methods text. A comparison mode aligns several complexes on a shared
antigen by sequence and superposes the binders.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

The same digest is a plain Python API in `fastpisa.report`
(`group_interface`, `interpret`, `compare`); `app/README.md` covers
deployment on Streamlit Community Cloud.

---

## Speed

One process, FreeSASA backend, `combined` mode, on cached reference entries
(water excluded):

| entry | atoms | interfaces (coordinates as deposited) | time | interfaces with `--symmetry crystal` | time |
|---|---|---|---|---|---|
| 1ktz | 1,493 | 1 | 0.1 s | 5 | 0.9 s |
| 1brs | 4,640 | 6 | 0.4 s | 18 | 4.6 s |
| 1e6e | 8,838 | 15 | 0.8 s | 27 | 8.7 s |
| 1prc | 10,087 | 75 | 1.6 s | 90 | 5.6 s |
| 1gpw | 10,673 | 12 | 0.9 s | 24 | 10.7 s |

Across the 2,000-entry blind benchmark, crystal mode took a median 3.4 s per
entry. Per-pair surfaces are computed only near each interface, and
candidate molecule pairs come from one pass over the atoms, so runtime scales
with the number and size of interfaces rather than with (molecules)².
Without `freesasa` the pure-Python surface engine is used; it gives the same
results (0.01% of total ASA, see [docs/surface_backends.md](docs/surface_backends.md))
about 5× more slowly.

---

## Reproducing the numbers

Everything above is reproducible offline from tables committed in
`tests/data/`:

| Command | What it checks |
|---|---|
| `pytest tests/ -q` | full suite, including accuracy regressions against PISA and COCOMAPS 2.0 |
| `python examples/benchmark_vs_pisa.py --report` | the 2,000-entry blind benchmark (`--n 2000` re-runs it: network, ~2.3 h) |
| `python examples/calibrate.py` | refits every solvation constant; a test fails if the shipped ones drift |
| `python examples/calibrate_entropy.py` | the one dissociation-entropy constant |
| `python examples/validate_crystal.py` | crystal mode on the 37 cached entries (`--blind` for the 60-entry draw) |
| `python examples/validate_assemblies.py` | assembly prediction against PISA's predictions |
| `python examples/compare_vs_pisa.py` | head-to-head table on cached entries (`--fetch <pdbid>` adds more) |
| `python examples/make_figures.py` | regenerates `docs/figures/` |
| `FASTPISA_SASA_BACKEND=python pytest tests/ -q` | the same suite on the pure-Python surface engine |

Ground truths: PISA's own published output from the EBI service
(`interfaces.pisa`, `multimers.pisa`), the PDBe PISA 2.0 JSON API for recent
assemblies, and the COCOMAPS 2.0 standalone code. The sampling frame and
seeds are in `fastpisa/reference/sampling.py` and
`tests/data/calibration/entries.json`.

---

## Caveats

- **Non-crystallographic symmetry is not expanded.** Only the `CRYST1` space
  group is; a capsid deposited as one icosahedral subunit stays one subunit.
  This accounts for 112 of the 198 interfaces missed in the blind benchmark.
- **Partial occupancy.** Areas are unreliable when many atoms have occupancy
  below 1. In a 60-entry blind draw, the two entries with more than 10%
  partial-occupancy heavy atoms had a 33% median area error against PISA,
  against 0.91% for the other 58.
- **Ligands and ions** are less accurate than chain pairs (see above). Lone
  metal ions carry the largest relative ΔG errors.
- **CSS** is a calibrated surrogate; exact CSS needs PISA's crystal-wide
  assembly analysis.
- **Default scope.** Without `--symmetry crystal`, fastPISA
  reports the interfaces present in the coordinates given (everything a
  predicted or cryo-EM model has). Run on a crystal entry, original PISA also
  reports packing interfaces; compare like with like.
- **COCOMAPS mode** implements a rule-based subset of COCOMAPS 2.0's
  interaction classes with fastPISA's geometric H-bond detector; it does not
  run HBPLUS or add hydrogens.

---

## Layout

```
fastpisa/
├── __init__.py            # analyze(), interfaces()
├── core.py                # the shared analysis core (every mode runs it once)
├── api.py                 # PISAInterfaceAnalyzer
├── cli.py                 # command line
├── report.py              # chain-group digests and comparisons (used by the app)
├── pae.py                 # PAE / ipTM / pLDDT confidence
├── viz.py, batch.py       # PyMOL / Mol* / heatmap output; parallel batches
├── parser/                # PDB(.gz) + mmCIF parsing
├── interface/             # molecules, contacts, H-bond / salt-bridge / disulfide rules
├── surface/               # Shrake-Rupley reference engine + FreeSASA accelerator
├── energy/                # solvation model, bond energies, dissociation, entropy
├── scoring/               # P-value, CSS
├── assembly/              # crystal expansion, assembly growth and prediction
├── cocomaps/              # COCOMAPS 2.0 interaction classes and contact maps
├── output/                # PDBe PISA JSON builders
└── reference/             # PISA reference fetching, calibration, benchmarks
app/                       # Interface Explorer (Streamlit)
examples/                  # calibration, validation, benchmark and figure scripts
```

---

## Licence and citation

**AGPL-3.0-or-later**, with an attribution term under section 7(b). In plain
terms:

- Use, run, study and share it freely, including inside a company and
  commercially.
- Distribute it or a modified version, and it must go out under this same
  licence with source available.
- **Run a modified version as a network service and section 13 applies:**
  you must offer that service's users the source of your modification.
  Hosting fastPISA as a closed service is not permitted; that clause is the
  reason for AGPL over plain GPL.
- Charging money is not restricted. Keeping a distributed or hosted
  modification *closed* is.
- It cannot be combined into proprietary software, or into a project whose
  licence will not carry these terms. If you need that, ask.

Dependencies are compatible: numpy/scipy BSD, freesasa MIT, gemmi MPL-2.0.

**If you publish results from fastPISA, please cite it.** `CITATION.cff`
has the machine-readable record. Cite the version you ran: numbers have
changed between versions, and [`CHANGELOG.md`](CHANGELOG.md) says how and
which results are affected. `analysis_provenance()` reports the version,
surface backend and options of a run, which is what belongs in a methods
section.

Original PISA is © Eugene Krissinel (CCP4) and is a separate work under the
CCP4 licence; fastPISA is an independent reimplementation containing no CCP4
code. Please also cite the PISA paper (Krissinel & Henrick, *J. Mol. Biol.*
**372**:774–797, 2007), and COCOMAPS 2.0 (Chawla *et al.*, *Bioinformatics*,
2025) if you use the contact-map mode.
