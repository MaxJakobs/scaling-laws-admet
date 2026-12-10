#!/bin/bash
# Download all tabular files from the OpenADMET Hugging Face org, pinned to commit SHAs.
# Structural files (PDB, structures.tar.gz) are skipped: not needed for property modelling.
# Usage: download_openadmet.sh <output_dir>
set -euo pipefail
OUT="$1"
mkdir -p "$OUT"
dl () {  # repo sha localdir file...
  local repo="$1" sha="$2" dir="$OUT/$3"; shift 3
  mkdir -p "$dir"
  for f in "$@"; do
    if [ ! -s "$dir/$f" ]; then
      curl -sSfL --retry 3 -m 600 -o "$dir/$f" "https://huggingface.co/datasets/openadmet/$repo/resolve/$sha/$f"
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "openadmet/$repo" "$sha" "$f" "$(wc -c < "$dir/$f" | tr -d ' ')" "$(shasum -a 256 "$dir/$f" | cut -d' ' -f1)" >> "$OUT/MANIFEST.tsv"
  done
}
printf 'hf_repo\tcommit_sha\tfile\tbytes\tsha256\n' > "$OUT/MANIFEST.tsv"
dl openadmet-expansionrx-challenge-data 6b898ccc43d10d25b230fb09e22a6e30c30022b5 expansionrx README.md expansion_data_raw.csv expansion_data_test.csv expansion_data_train.csv
dl openadmet-expansionrx-challenge-train-data f40a23ea75a56560e9a1ce6ddc1586dd6a1f25d9 expansionrx_train_release README.md expansion_data_train.csv expansion_data_train_raw.csv
dl openadmet-expansionrx-challenge-test-data-blinded f4198a09ff232c445f9afef155424b7a5b573cc0 expansionrx_test_blinded README.md expansion_data_test_blinded.csv
dl openadmet-expansionrx-challenge-teaser 758ef37322a4ee4d609376fe4709f1e33933cb01 expansionrx_teaser README.md expansion_data_teaser.csv
dl ASAP_Polaris_OpenADMET_challenge 060aee45a3cf2ab030b325e16c301a06d2d19d71 asap_polaris README.md ADMET.csv Potency.csv
dl pxr-challenge-train-test 063e723841063c2dfa86231f58fb59a6a738d113 pxr_challenge README.md pxr-challenge_96-compound-uscale-semi-pure_TRAIN.csv pxr-challenge_DRC_plot_data_TEST_UNBLINDED.parquet pxr-challenge_DRC_plot_data_TRAIN.parquet pxr-challenge_TEST_BLINDED.csv pxr-challenge_TEST_PHASE_1_UNBLINDED.csv pxr-challenge_TEST_PHASE_2_UNBLINDED.csv pxr-challenge_TRAIN.csv pxr-challenge_counter-assay_TRAIN.csv pxr-challenge_htchem-libraries_TRAIN.csv pxr-challenge_single_concentration_TRAIN.csv pxr-challenge_structure_TEST_BLINDED.csv pxr-challenge_structure_TEST_identifiers.parquet
dl cyp-challenge-train-test 5ab9dd9daee4dd98840ad585455a2b5aa386f5d0 cyp_challenge README.md cyp-challenge-TEST-BLINDED.csv cyp-challenge-TEST-BLINDED_structures.csv cyp-challenge-TEST-UNBLINDED_Emax.csv cyp-challenge-TEST-UNBLINDED_TDI.csv cyp-challenge-TEST-UNBLINDED_inhibition.csv cyp-challenge-TRAIN_Emax.csv cyp-challenge-TRAIN_TDI.csv cyp-challenge-TRAIN_inhibition.csv cyp-challenge-single-concentration-FULL.csv cyp-challenge-single-concentration-TRAIN.csv
dl Octant_CYP_inhibition_reactivity_blog_release 96dc1cceaa545a22041d1e16a9c2524a658403f8 octant_cyp_blog README.md inhibition.tsv inhibition_wells.tsv reactivity.tsv reactivity_wells.tsv will_it_fly_in_mass_spec.tsv
dl ahr-induction 64b59ae7f4b9a7b854c5f1c2c722be069dd6fcde ahr_induction README.md ahr_counter_screen.csv ahr_drc.csv ahr_single_concentration.csv
dl pka-modeling-data f988761ada629275206973000dfd03e87dc46620 pka README.md pka_measurements.csv
dl alchemistry-2027-antiviral-blind-challenge 156820e583c5b471dabbee383ced1920aa9cef59 alchemistry_2027_antiviral README.md alchemistry-2027-challenge_TEST_BLINDED.csv
dl openbind-blind-challenge-1 5dd31e1f9efdc1c98fddfe9aeab7ff87cbdd2099 openbind_1 README.md openbind-blind-challenge-1-TEST-BLINDED.csv
echo done
