#!/bin/sh
# Usage: sh formulas/build.sh  (needs tectonic and pdftocairo; TECTONIC=path to override)
cd "$(dirname "$0")" || exit 1
out=$(mktemp -d)
${TECTONIC:-tectonic} -o "$out" formulas.tex || exit 1
page=1
for name in lbp heaviside legend geq_centre mean variance contrast lda pinv \
    contrast_short energy entropy title_neq; do
  pdftocairo -svg -f $page -l $page "$out/formulas.pdf" "$name.svg"
  page=$((page + 1))
done
rm -r "$out"
