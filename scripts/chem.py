"""Structure standardisation shared by the train (ChEMBL) and test (OpenADMET) pipelines.

One function, one definition of "the same molecule", used on both sides of the split:

  parse -> RDKit Cleanup (normalise, disconnect metals, reionise) -> largest organic fragment
  (salt / solvent stripping) -> neutralise -> drop isotope labels -> canonical isomeric SMILES
  + standard InChIKey.

Identity keys
  inchikey : full standard InChIKey of the neutral parent (stereo-aware). Used to aggregate
             replicate measurements.
  ik14     : first block of the InChIKey (connectivity only). Used for train/test overlap
             removal, so that no stereoisomer / racemate of a test compound stays in train.

Two levels of acceptance come out of the same call:
  parsed : RDKit could turn the input into a parent structure with an InChIKey
           (all that the UNCURATED set and the leakage purge require)
  ok     : parsed AND a well-defined single organic small molecule
           (required by the CURATED set and by usable test rows); `reason` says why not

Tautomers are NOT canonicalised (RDKit's canonical tautomer is slow and occasionally
chemically odd); standard InChI already merges simple mobile-H tautomers.
"""
from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Elements accepted in a curated small molecule (H B C N O F Si P S Cl Se Br I).
ALLOWED_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
MIN_HEAVY, MAX_HEAVY = 6, 100          # ~ MW 80 .. 1400
_SALT_METALS = {3, 11, 19, 37, 55, 12, 20, 38, 56}   # Li Na K Rb Cs Mg Ca Sr Ba
# A second fragment at least this large (heavy atoms) AND at least this fraction of the
# largest one is treated as a real second component (mixture / co-crystal), not a counter-ion.
MIX_MIN_HEAVY, MIX_MIN_FRAC = 12, 0.5

_chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_uncharger = rdMolStandardize.Uncharger()


def standardize(smiles: str) -> dict:
    """Return dict(parsed, ok, reason, smiles_std, inchikey, ik14, mw, n_heavy, flags).

    `reason` is the first strict criterion that fails ('' when ok). `flags` is a ';'-joined
    string of informational notes about what the standardiser changed."""
    out = dict(parsed=False, ok=False, reason="", smiles_std=None, inchikey=None, ik14=None,
               mw=None, n_heavy=None, flags="")
    if not isinstance(smiles, str) or not smiles.strip():
        out["reason"] = "no_structure"
        return out
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        mol = None
    if mol is None:
        out["reason"] = "unparseable"
        return out

    flags, reason = [], ""
    # A covalently bound metal / metalloid means an organometallic or coordination complex.
    # Cleanup() silently disconnects it and leaves a ligand that is NOT the tested compound
    # (e.g. auranofin -> its thiosugar). Alkali / alkaline-earth atoms drawn with a covalent bond
    # are just salts and are handled by the disconnection + stripping below.
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z not in ALLOWED_ATOMS and z not in _SALT_METALS and a.GetDegree() > 0:
            reason = "organometallic"
            break
    try:
        mol = rdMolStandardize.Cleanup(mol)
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if len(frags) > 1:
            sizes = sorted((f.GetNumHeavyAtoms() for f in frags), reverse=True)
            if sizes[1] >= MIX_MIN_HEAVY and sizes[1] >= MIX_MIN_FRAC * sizes[0]:
                reason = reason or "mixture"
            flags.append("salt_or_solvate_stripped")
        mol = _chooser.choose(mol)
        mol = _uncharger.uncharge(mol)
        had_iso = False
        for a in mol.GetAtoms():
            if a.GetIsotope():
                a.SetIsotope(0)
                had_iso = True
        if had_iso:
            flags.append("isotope_label_removed")
            mol = Chem.RemoveHs(mol)       # former [2H]/[3H] are ordinary implicit H now
        Chem.SanitizeMol(mol)
        smi = Chem.MolToSmiles(mol)
        ik = Chem.MolToInchiKey(mol)
    except Exception:
        out["reason"] = "standardisation_failed"
        return out
    if not smi or not ik:
        out["reason"] = "no_inchikey"
        return out

    nums = {a.GetAtomicNum() for a in mol.GetAtoms()}
    n_heavy = mol.GetNumHeavyAtoms()
    if not reason:
        if 6 not in nums:
            reason = "no_carbon"
        elif not nums <= ALLOWED_ATOMS:
            reason = "disallowed_element"
        elif n_heavy < MIN_HEAVY:
            reason = "too_small"
        elif n_heavy > MAX_HEAVY:
            reason = "too_large"
        elif any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            reason = "radical"
    if sum(a.GetFormalCharge() for a in mol.GetAtoms()) != 0:
        flags.append("permanent_charge")   # e.g. quaternary ammonium; kept, but flagged
    out.update(parsed=True, ok=(reason == ""), reason=reason, smiles_std=smi, inchikey=ik, ik14=ik[:14],
               mw=round(Descriptors.MolWt(mol), 3), n_heavy=n_heavy, flags=";".join(flags))
    return out


def standardize_many(smiles_list, desc: str = "") -> "list[dict]":
    """Standardise a list of SMILES, caching repeats."""
    cache: dict = {}
    res = []
    for s in smiles_list:
        if s not in cache:
            cache[s] = standardize(s)
        res.append(cache[s])
    return res
