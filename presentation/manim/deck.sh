#!/bin/sh
# usage: sh deck.sh [l|m|h|html]
#   l, m, h: render at that quality (h for the recording; l is fast but aliased)
#   html: no render, only rebuild slides/deck.html from the last render
set -e
cd "$(dirname "$0")"
BIN=~/anaconda3/envs/manim/bin
QUALITY=${1:-h}
SCENES="Title Contents Data Idea LBP Encoding Repeat Features LDAClassifier TopResults
        Combinations Subsets Challenges Rotation FeatureCount Thanks"

render() {
    $BIN/manim-slides render "$@" --quality="$QUALITY"
}

if [ "$QUALITY" != html ]; then
    render problem.py Title Contents Data Idea
    render method.py LBP Encoding Repeat Features LDAClassifier
    render results.py TopResults Combinations Subsets
    render takeaways.py Challenges Rotation FeatureCount Thanks
fi
$BIN/manim-slides convert $SCENES slides/deck.html --one-file

echo "open $(pwd)/slides/deck.html in a browser (S for speaker notes), or present with:"
echo "$BIN/manim-slides --show-info-window" $SCENES
