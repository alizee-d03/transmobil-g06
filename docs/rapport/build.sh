#!/usr/bin/env bash
# Construit docs/rapport.pdf à partir de docs/rapport/rapport.md (à lancer depuis la racine du dépôt).
# Prérequis : pandoc >= 3 et Chrome ou Chromium (formules en MathML, rendues nativement).
#   PANDOC=pandoc CHROME=google-chrome bash docs/rapport/build.sh
set -euo pipefail
PANDOC=${PANDOC:-pandoc}
CHROME=${CHROME:-google-chrome}
cd docs/rapport
"$PANDOC" rapport.md --from markdown --to html5 --standalone --mathml --embed-resources \
  --css rapport.css --metadata pagetitle="Rapport TransMobil G06" -o rapport.html
DIR=$PWD
if command -v cygpath >/dev/null; then DIR=/$(cygpath -m "$PWD"); fi  # Git Bash sous Windows
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="${DIR#/}/../rapport.pdf" "file://$DIR/rapport.html"
rm rapport.html
echo "docs/rapport.pdf écrit"
