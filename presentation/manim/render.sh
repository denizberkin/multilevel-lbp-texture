#!/bin/sh
# usage: sh render.sh [l|m|h]   (h for the recording; l is fast but looks aliased)
set -e
cd "$(dirname "$0")"
BIN=~/anaconda3/envs/manim/bin
QUALITY=${1:-h}

render() {
    $BIN/manim-slides render "$@" --quality="$QUALITY"
}

render problem.py Title Contents Data Idea
render method.py LBP Encoding Repeat Features LDAClassifier
render results.py TopResults Combinations Subsets
render takeaways.py Challenges Rotation FeatureCount Thanks
