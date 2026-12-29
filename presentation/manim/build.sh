#!/bin/sh
# usage: sh build.sh [onefile|linked]   makes presentation/deck.html from the last render
#   onefile: every animation inside the html
#   linked:  the html plays its videos from presentation/deck_assets/
set -e
cd "$(dirname "$0")"
BIN=~/anaconda3/envs/manim/bin
SCENES="Title Contents Data Idea LBP Encoding Repeat Features LDAClassifier TopResults
        Combinations Subsets Challenges Rotation FeatureCount Thanks"

case "$1" in
    onefile|"") FLAG=--one-file ;;
    linked) FLAG= ;;
    *) echo "usage: sh build.sh [onefile|linked]"; exit 1 ;;
esac

rm -rf ../deck_assets  # videos of an earlier linked build
$BIN/manim-slides convert $SCENES ../deck.html $FLAG
echo "open $(cd .. && pwd)/deck.html in a browser (S for speaker notes)"
