# Reference: Natively Supported Residues and Modifications

The v1.3.0 checkpoints predict 100 residues: the 20 standard amino acids and selenocysteine, and 79
modified residues and N-terminal modifications. The v1.2.0 checkpoint predicts 30 of them, marked in
the "In v1.2.0" column of each table. The sets are in
[`instanovo/configs/residues/v1.3.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/residues/v1.3.0.yaml)
and
[`instanovo/configs/residues/v1.2.0.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/residues/v1.2.0.yaml).

A modified residue is written in ProForma with its UNIMOD accession, e.g. `M[UNIMOD:35]`. A token
without a residue, e.g. `[UNIMOD:1]`, is an N-terminal modification, which is predicted only at the
start of a peptide. There are no C-terminal modifications: labels with one, such as
`PEPTIDEK-(+21.981943)`, are dropped from training and evaluation. Masses are monoisotopic, Δ mass is the modification's mass difference in UNIMOD. The masses in `residues/v1.3.0.yaml` are each
residue's mass plus that UNIMOD difference, and a test checks every token against UNIMOD's
`delta_mono_mass`. `residues/v1.2.0.yaml` keeps the masses its released checkpoint was trained with,
including phosphorylation at 79.966 Da, rounded from UNIMOD's 79.966331.
The modification is given by its UNIMOD name, which often differs from the biological one: for
example, hydroxyproline is `P[UNIMOD:35]` (Oxidation) and citrullination is `R[UNIMOD:7]`
(Deamidated). The "Also known as" column gives the common names and UNIMOD's description of the
modification.

Some of these residues are rarely predicted correctly and can be suppressed at inference, see
[Suppressed Residues](#suppressed-residues). The default list,
[`low_recall.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/inference/suppression/low_recall.yaml), names them.

## Amino acids

| Residue | Token | Mass (Da) | In v1.2.0 |
| --- | --- | ---: | :---: |
| Glycine | `G` | 57.0215 | ✓ |
| Alanine | `A` | 71.0371 | ✓ |
| Serine | `S` | 87.0320 | ✓ |
| Proline | `P` | 97.0528 | ✓ |
| Valine | `V` | 99.0684 | ✓ |
| Threonine | `T` | 101.0477 | ✓ |
| Cysteine | `C` | 103.0092 | ✓ |
| Leucine | `L` | 113.0841 | ✓ |
| Isoleucine | `I` | 113.0841 | ✓ |
| Asparagine | `N` | 114.0429 | ✓ |
| Aspartic acid | `D` | 115.0269 | ✓ |
| Glutamine | `Q` | 128.0586 | ✓ |
| Lysine | `K` | 128.0950 | ✓ |
| Glutamic acid | `E` | 129.0426 | ✓ |
| Methionine | `M` | 131.0405 | ✓ |
| Histidine | `H` | 137.0589 | ✓ |
| Phenylalanine | `F` | 147.0684 | ✓ |
| Arginine | `R` | 156.1011 | ✓ |
| Tyrosine | `Y` | 163.0633 | ✓ |
| Tryptophan | `W` | 186.0793 | ✓ |
| Selenocysteine | `U` | 150.9536 |  |

## Modified residues and N-terminal modifications

| Token | Residue | Modification (UNIMOD) | Also known as | Δ mass (Da) | UNIMOD | In v1.2.0 |
| --- | --- | --- | --- | ---: | --- | :---: |
| `[UNIMOD:1]` | N-terminus | Acetyl | N-terminal acetylation | +42.0106 | [1](https://www.unimod.org/modifications_view.php?editid1=1) | ✓ |
| `[UNIMOD:4]` | N-terminus | Carbamidomethyl | N-terminal carbamidomethylation, Iodoacetamide derivative | +57.0215 | [4](https://www.unimod.org/modifications_view.php?editid1=4) |  |
| `[UNIMOD:5]` | N-terminus | Carbamyl | N-terminal carbamylation | +43.0058 | [5](https://www.unimod.org/modifications_view.php?editid1=5) | ✓ |
| `[UNIMOD:5][UNIMOD:385]` | N-terminus | Carbamyl + Ammonia-loss | N-terminal carbamylation with ammonia loss, Carbamylation + Loss of ammonia | +25.9793 | [5](https://www.unimod.org/modifications_view.php?editid1=5), [385](https://www.unimod.org/modifications_view.php?editid1=385) |  |
| `[UNIMOD:6]` | N-terminus | Carboxymethyl | N-terminal carboxymethylation, Iodoacetic acid derivative | +58.0055 | [6](https://www.unimod.org/modifications_view.php?editid1=6) |  |
| `[UNIMOD:122]` | N-terminus | Formyl | N-terminal formylation | +27.9949 | [122](https://www.unimod.org/modifications_view.php?editid1=122) |  |
| `[UNIMOD:141]` | N-terminus | Amidine | amidination of lysines or N-terminal amines with methyl acetimidate | +41.0265 | [141](https://www.unimod.org/modifications_view.php?editid1=141) |  |
| `[UNIMOD:214]` | N-terminus | iTRAQ4plex | iTRAQ 4-plex label, Representative mass and accurate mass for 116 & 117 | +144.1021 | [214](https://www.unimod.org/modifications_view.php?editid1=214) |  |
| `[UNIMOD:254]` | N-terminus | Delta:H(2)C(2) | Acetaldehyde +26 | +26.0157 | [254](https://www.unimod.org/modifications_view.php?editid1=254) |  |
| `[UNIMOD:256]` | N-terminus | Delta:H(4)C(3) | Propionaldehyde +40 | +40.0313 | [256](https://www.unimod.org/modifications_view.php?editid1=256) |  |
| `[UNIMOD:385]` | N-terminus | Ammonia-loss | N-terminal ammonia loss, Loss of ammonia | -17.0265 | [385](https://www.unimod.org/modifications_view.php?editid1=385) | ✓ |
| `[UNIMOD:403]` | N-terminus | Ser->LacticAcid | lactic acid from N-term Ser | -15.0109 | [403](https://www.unimod.org/modifications_view.php?editid1=403) |  |
| `[UNIMOD:737]` | N-terminus | TMT6plex | TMT 6/10/11-plex label, Sixplex Tandem Mass Tag® | +229.1629 | [737](https://www.unimod.org/modifications_view.php?editid1=737) |  |
| `[UNIMOD:1009]` | N-terminus | Thiazolidine | formaldehyde adduct | +12.0000 | [1009](https://www.unimod.org/modifications_view.php?editid1=1009) |  |
| `[UNIMOD:2016]` | N-terminus | TMTpro | TMTpro 16/18-plex label, TMTpro 16plex Tandem Mass Tag | +304.2071 | [2016](https://www.unimod.org/modifications_view.php?editid1=2016) |  |
| `S[UNIMOD:5]` | Serine | Carbamyl | Carbamylation | +43.0058 | [5](https://www.unimod.org/modifications_view.php?editid1=5) |  |
| `S[UNIMOD:21]` | Serine | Phospho | phosphoserine, phosphorylation | +79.9663 | [21](https://www.unimod.org/modifications_view.php?editid1=21) | ✓ |
| `S[UNIMOD:122]` | Serine | Formyl | Formylation | +27.9949 | [122](https://www.unimod.org/modifications_view.php?editid1=122) |  |
| `S[UNIMOD:385]` | Serine | Ammonia-loss | Loss of ammonia | -17.0265 | [385](https://www.unimod.org/modifications_view.php?editid1=385) |  |
| `S[UNIMOD:737]` | Serine | TMT6plex | TMT 6/10/11-plex label, Sixplex Tandem Mass Tag® | +229.1629 | [737](https://www.unimod.org/modifications_view.php?editid1=737) |  |
| `P[UNIMOD:35]` | Proline | Oxidation | hydroxyproline, Oxidation or Hydroxylation | +15.9949 | [35](https://www.unimod.org/modifications_view.php?editid1=35) |  |
| `T[UNIMOD:21]` | Threonine | Phospho | phosphothreonine, phosphorylation | +79.9663 | [21](https://www.unimod.org/modifications_view.php?editid1=21) | ✓ |
| `T[UNIMOD:23]` | Threonine | Dehydrated | dehydration (dehydrobutyrine) | -18.0106 | [23](https://www.unimod.org/modifications_view.php?editid1=23) |  |
| `T[UNIMOD:385]` | Threonine | Ammonia-loss | Loss of ammonia | -17.0265 | [385](https://www.unimod.org/modifications_view.php?editid1=385) |  |
| `C[UNIMOD:4]` | Cysteine | Carbamidomethyl | carbamidomethylation (iodoacetamide alkylation), Iodoacetamide derivative | +57.0215 | [4](https://www.unimod.org/modifications_view.php?editid1=4) | ✓ |
| `C[UNIMOD:26]` | Cysteine | Pyro-carbamidomethyl | pyro-carbamidomethylation, S-carbamoylmethylcysteine cyclization (N-terminus) | +39.9949 | [26](https://www.unimod.org/modifications_view.php?editid1=26) |  |
| `C[UNIMOD:55]` | Cysteine | Glutathione | glutathionylation, glutathione disulfide | +305.0682 | [55](https://www.unimod.org/modifications_view.php?editid1=55) |  |
| `C[UNIMOD:303]` | Cysteine | DeStreak | Cysteine mercaptoethanol | +75.9983 | [303](https://www.unimod.org/modifications_view.php?editid1=303) |  |
| `C[UNIMOD:312]` | Cysteine | Cysteinyl | cysteinylation | +119.0041 | [312](https://www.unimod.org/modifications_view.php?editid1=312) |  |
| `C[UNIMOD:368]` | Cysteine | Cys->Dha | dehydroalanine, Dehydroalanine (from Cysteine) | -33.9877 | [368](https://www.unimod.org/modifications_view.php?editid1=368) |  |
| `C[UNIMOD:382]` | Cysteine | Cys->PyruvicAcid | pyruvic acid from N-term cys | -33.0037 | [382](https://www.unimod.org/modifications_view.php?editid1=382) |  |
| `C[UNIMOD:893]` | Cysteine | CarbamidomethylDTT | Carbamidomethylated DTT modification of cysteine | +209.0180 | [893](https://www.unimod.org/modifications_view.php?editid1=893) |  |
| `N[UNIMOD:7]` | Asparagine | Deamidated | deamidation | +0.9840 | [7](https://www.unimod.org/modifications_view.php?editid1=7) | ✓ |
| `N[UNIMOD:43]` | Asparagine | HexNAc | N-glycosylation (HexNAc), N-Acetylhexosamine | +203.0794 | [43](https://www.unimod.org/modifications_view.php?editid1=43) |  |
| `N[UNIMOD:170]` | Asparagine | Delta:H(-1)N(-1)18O(1) | glycosylated asparagine 18O labeling | +2.9883 | [170](https://www.unimod.org/modifications_view.php?editid1=170) |  |
| `N[UNIMOD:385]` | Asparagine | Ammonia-loss | Loss of ammonia | -17.0265 | [385](https://www.unimod.org/modifications_view.php?editid1=385) |  |
| `D[UNIMOD:23]` | Aspartic acid | Dehydrated | dehydration (succinimide) | -18.0106 | [23](https://www.unimod.org/modifications_view.php?editid1=23) |  |
| `D[UNIMOD:1870]` | Aspartic acid | Cation:Fe[III] | iron(III) adduct, Replacement of 3 protons by iron | +52.9115 | [1870](https://www.unimod.org/modifications_view.php?editid1=1870) |  |
| `Q[UNIMOD:7]` | Glutamine | Deamidated | deamidation | +0.9840 | [7](https://www.unimod.org/modifications_view.php?editid1=7) | ✓ |
| `Q[UNIMOD:28]` | Glutamine | Gln->pyro-Glu | pyroglutamate (from glutamine), Pyro-glu from Q | -17.0265 | [28](https://www.unimod.org/modifications_view.php?editid1=28) |  |
| `K[UNIMOD:1]` | Lysine | Acetyl | lysine acetylation | +42.0106 | [1](https://www.unimod.org/modifications_view.php?editid1=1) |  |
| `K[UNIMOD:3]` | Lysine | Biotin | biotinylation | +226.0776 | [3](https://www.unimod.org/modifications_view.php?editid1=3) |  |
| `K[UNIMOD:5]` | Lysine | Carbamyl | carbamylation | +43.0058 | [5](https://www.unimod.org/modifications_view.php?editid1=5) |  |
| `K[UNIMOD:34]` | Lysine | Methyl | monomethyllysine, methylation | +14.0157 | [34](https://www.unimod.org/modifications_view.php?editid1=34) |  |
| `K[UNIMOD:36]` | Lysine | Dimethyl | dimethyllysine, dimethylation | +28.0313 | [36](https://www.unimod.org/modifications_view.php?editid1=36) |  |
| `K[UNIMOD:37]` | Lysine | Trimethyl | trimethyllysine, trimethylation | +42.0470 | [37](https://www.unimod.org/modifications_view.php?editid1=37) |  |
| `K[UNIMOD:58]` | Lysine | Propionyl | propionylation, Propionate labeling reagent light form (N-term & K) | +56.0262 | [58](https://www.unimod.org/modifications_view.php?editid1=58) |  |
| `K[UNIMOD:64]` | Lysine | Succinyl | succinylation, Succinic anhydride labeling reagent light form (N-term & K) | +100.0160 | [64](https://www.unimod.org/modifications_view.php?editid1=64) |  |
| `K[UNIMOD:121]` | Lysine | GG | ubiquitination (diglycine remnant), ubiquitinylation residue | +114.0429 | [121](https://www.unimod.org/modifications_view.php?editid1=121) |  |
| `K[UNIMOD:122]` | Lysine | Formyl | formylation | +27.9949 | [122](https://www.unimod.org/modifications_view.php?editid1=122) |  |
| `K[UNIMOD:214]` | Lysine | iTRAQ4plex | iTRAQ 4-plex label, Representative mass and accurate mass for 116 & 117 | +144.1021 | [214](https://www.unimod.org/modifications_view.php?editid1=214) |  |
| `K[UNIMOD:259]` | Lysine | Label:13C(6)15N(2) | heavy lysine, SILAC (+8), 13C(6) 15N(2) Silac label | +8.0142 | [259](https://www.unimod.org/modifications_view.php?editid1=259) |  |
| `K[UNIMOD:481]` | Lysine | Label:2H(4) | deuterated lysine, SILAC (+4), 4,4,5,5-D4 Lysine | +4.0251 | [481](https://www.unimod.org/modifications_view.php?editid1=481) |  |
| `K[UNIMOD:737]` | Lysine | TMT6plex | TMT 6/10/11-plex label, Sixplex Tandem Mass Tag® | +229.1629 | [737](https://www.unimod.org/modifications_view.php?editid1=737) |  |
| `K[UNIMOD:747]` | Lysine | Malonyl | malonylation | +86.0004 | [747](https://www.unimod.org/modifications_view.php?editid1=747) |  |
| `K[UNIMOD:1289]` | Lysine | Butyryl | butyrylation | +70.0419 | [1289](https://www.unimod.org/modifications_view.php?editid1=1289) |  |
| `K[UNIMOD:1363]` | Lysine | Crotonyl | crotonylation | +68.0262 | [1363](https://www.unimod.org/modifications_view.php?editid1=1363) |  |
| `K[UNIMOD:2016]` | Lysine | TMTpro | TMTpro 16/18-plex label, TMTpro 16plex Tandem Mass Tag | +304.2071 | [2016](https://www.unimod.org/modifications_view.php?editid1=2016) |  |
| `E[UNIMOD:4]` | Glutamic acid | Carbamidomethyl | Iodoacetamide derivative | +57.0215 | [4](https://www.unimod.org/modifications_view.php?editid1=4) |  |
| `E[UNIMOD:27]` | Glutamic acid | Glu->pyro-Glu | pyroglutamate (from glutamic acid), Pyro-glu from E | -18.0106 | [27](https://www.unimod.org/modifications_view.php?editid1=27) |  |
| `E[UNIMOD:34]` | Glutamic acid | Methyl | methyl ester, methylation | +14.0157 | [34](https://www.unimod.org/modifications_view.php?editid1=34) |  |
| `E[UNIMOD:299]` | Glutamic acid | Carboxy | gamma-carboxyglutamate, carboxylation | +43.9898 | [299](https://www.unimod.org/modifications_view.php?editid1=299) |  |
| `E[UNIMOD:1870]` | Glutamic acid | Cation:Fe[III] | iron(III) adduct, Replacement of 3 protons by iron | +52.9115 | [1870](https://www.unimod.org/modifications_view.php?editid1=1870) |  |
| `M[UNIMOD:4]` | Methionine | Carbamidomethyl | Iodoacetamide derivative | +57.0215 | [4](https://www.unimod.org/modifications_view.php?editid1=4) |  |
| `M[UNIMOD:5]` | Methionine | Carbamyl | Carbamylation | +43.0058 | [5](https://www.unimod.org/modifications_view.php?editid1=5) |  |
| `M[UNIMOD:35]` | Methionine | Oxidation | methionine sulfoxide, oxidation, Oxidation or Hydroxylation | +15.9949 | [35](https://www.unimod.org/modifications_view.php?editid1=35) | ✓ |
| `M[UNIMOD:766]` | Methionine | Met-loss+Acetyl | N-terminal methionine loss and acetylation, Removal of initiator methionine from protein N-terminus, then acetylation of the new N-terminus | -89.0299 | [766](https://www.unimod.org/modifications_view.php?editid1=766) |  |
| `H[UNIMOD:4]` | Histidine | Carbamidomethyl | Iodoacetamide derivative | +57.0215 | [4](https://www.unimod.org/modifications_view.php?editid1=4) |  |
| `R[UNIMOD:7]` | Arginine | Deamidated | citrullination, Deamidation | +0.9840 | [7](https://www.unimod.org/modifications_view.php?editid1=7) |  |
| `R[UNIMOD:34]` | Arginine | Methyl | monomethylarginine, methylation | +14.0157 | [34](https://www.unimod.org/modifications_view.php?editid1=34) |  |
| `R[UNIMOD:36]` | Arginine | Dimethyl | dimethylarginine, dimethylation | +28.0313 | [36](https://www.unimod.org/modifications_view.php?editid1=36) |  |
| `R[UNIMOD:188]` | Arginine | Label:13C(6) | heavy arginine, SILAC (+6), 13C(6) Silac label | +6.0201 | [188](https://www.unimod.org/modifications_view.php?editid1=188) |  |
| `R[UNIMOD:267]` | Arginine | Label:13C(6)15N(4) | heavy arginine, SILAC (+10), 13C(6) 15N(4) Silac label | +10.0083 | [267](https://www.unimod.org/modifications_view.php?editid1=267) |  |
| `Y[UNIMOD:21]` | Tyrosine | Phospho | phosphotyrosine, phosphorylation | +79.9663 | [21](https://www.unimod.org/modifications_view.php?editid1=21) | ✓ |
| `Y[UNIMOD:35]` | Tyrosine | Oxidation | hydroxytyrosine (DOPA), Oxidation or Hydroxylation | +15.9949 | [35](https://www.unimod.org/modifications_view.php?editid1=35) |  |
| `Y[UNIMOD:275]` | Tyrosine | Nitrosyl | nitrosylation | +28.9902 | [275](https://www.unimod.org/modifications_view.php?editid1=275) |  |
| `W[UNIMOD:35]` | Tryptophan | Oxidation | hydroxytryptophan, Oxidation or Hydroxylation | +15.9949 | [35](https://www.unimod.org/modifications_view.php?editid1=35) |  |
| `W[UNIMOD:351]` | Tryptophan | Trp->Kynurenin | kynurenine, tryptophan oxidation to kynurenin | +3.9949 | [351](https://www.unimod.org/modifications_view.php?editid1=351) |  |
| `W[UNIMOD:425]` | Tryptophan | Dioxidation | N-formylkynurenine, dihydroxy | +31.9898 | [425](https://www.unimod.org/modifications_view.php?editid1=425) |  |

## Suppressed Residues

Some residues that InstaNovo is trained to recognize are suppressed at inference time: their
predicted log-probability is set to `-inf` (via the `suppressed_residues` field in the inference
config), so the model can never output them in a prediction.

This isn't because the model never saw them during training — it did. It's because they occur so
rarely in the training corpus that the model never learned to predict them reliably: the `low_recall`
list holds the residues the checkpoint mostly gets wrong, with recall or precision below 10% on held-out
spectra, and residues with too few examples to judge. In practice this means any prediction containing one of them is
far more likely to be a mistake than a genuine detection, so suppressing them trades a small amount
of theoretical vocabulary coverage for a meaningful gain in the reliability of the predictions the
model does make.

Every decoder applies the list: greedy, beam and knapsack-beam search, and InstaNovo+, both on its
own (`instanovo diffusion predict`) and as the refinement stage.

The `low_recall` lists belong to the checkpoint they were measured on. Training a v1.3.0 model with
`make train_instanovo_v1.3.0` or `make train_instanovoplus_v1.3.0` re-derives the list for the new
checkpoint, see [Reproducing a released model](../how-to/training.md#reproducing-a-released-model).

### Choosing a suppression list

The list comes from the `suppression` config group in
[`instanovo/configs/inference/suppression/`](https://github.com/instadeepai/InstaNovo/tree/main/instanovo/configs/inference/suppression),
which every inference config includes. Choose another option with `suppression=<name>`:

| Option | Suppresses |
|---|---|
| `low_recall` (default) | `(+25.98)`, and the residues the v1.3.0 transformer checkpoint mostly gets wrong or has too few examples of. [`low_recall.yaml`](https://github.com/instadeepai/InstaNovo/blob/main/instanovo/configs/inference/suppression/low_recall.yaml) lists them |
| `low_recall_instanovoplus` | the same, measured on the v1.3.0 InstaNovo+ checkpoint, once it has been derived |
| `new_in_v1_3_0` | `(+25.98)` and every residue added in v1.3.0, leaving the 30 residues of v1.2.0 |
| `none` | nothing |

The two shipped lists are written for the v1.3.0 vocabulary. A residue the checkpoint doesn't have is
skipped without a warning, so `low_recall` suppresses the residues of its list that a v1.3.0 checkpoint
has and nothing with v1.2.0, which has none of them. A list you write yourself in `suppressed_residues` is
applied as written, and a name the checkpoint doesn't know is reported as a warning.

```bash
instanovo predict --data-path ./spectra.mgf --output-path predictions.csv suppression=new_in_v1_3_0
```

### Suppressing residues you do not expect

You can also suppress residues for your own data. If a modification cannot be in your sample — no
phosphopeptide enrichment, no TMT labelling, no alkylation — suppressing it stops the model from
proposing it. Set the list on the command line:

```bash
instanovo predict --data-path ./spectra.mgf --output-path predictions.csv \
  'suppressed_residues=["(+25.98)","S[UNIMOD:21]","T[UNIMOD:21]","Y[UNIMOD:21]"]'
```

This replaces the list the `suppression` option chose rather than adding to it, so copy in any of
its entries you still want suppressed. Use the residue names exactly as they appear in the residue
configuration, a name that is not in the model's vocabulary is ignored with a warning.

### Unexpected residues in predictions

An unusual modification in a prediction is not always a real detection. When the model is uncertain
about a spectrum, a rarely seen residue can fill a gap in the sequence that it cannot explain any
other way. Check the confidence of such predictions (`log_probs` and `token_log_probs`, see the
[prediction output reference](./prediction_output.md)) before trusting them, and suppress the
residue if it is not plausible for your sample.

To filter predictions at a controlled false discovery rate, use
[Winnow](https://github.com/instadeepai/winnow) (`pip install winnow-fdr`). It reads the beam
predictions InstaNovo writes and, by default, uses a pretrained calibrator:

```bash
instanovo transformer predict --data-path spectra.mgf --output-path predictions.csv
winnow predict dataset.spectrum_path_or_directory=spectra.mgf \
    dataset.predictions_path=predictions.csv fdr_control.fdr_threshold=0.01
```

The Winnow README lists the other options.
