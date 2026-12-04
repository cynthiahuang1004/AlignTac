#!/bin/bash
# Two-way sync with the Overleaf project (id 6ab1c9afe47f399544728ef3).
#   ./sync_overleaf.sh pull   # Overleaf -> this directory
#   ./sync_overleaf.sh push   # this directory -> Overleaf (commits with message $2)
# Needs an Overleaf git token in $OVERLEAF_TOKEN (Overleaf > Account > Git integration).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
URL="https://git:${OVERLEAF_TOKEN:?set OVERLEAF_TOKEN}@git.overleaf.com/6ab1c9afe47f399544728ef3"
TMP=$(mktemp -d); git clone -q "$URL" "$TMP"
# Since 2026-11-30 the Overleaf project holds only the RSS 2027 Stage-1 draft (rss2027.tex). The RoboSoft sources (main.tex,
# main_long.tex, sections*, data, other figures) stay in this directory only; the last Overleaf state with them is
# overleaf_backups/overleaf-before-rss-cleanup-2026-11-30.zip, their PDFs are in versions/RoboSoft2027_*_2026-11-30.pdf.
FILES="rss2027.tex rss2027_refs.bib refs.bib notation.tex IEEEtran.cls figures/fig1_teaser.pdf figures/rss_fig2_pipeline.pdf figures/rss_fig3_align.pdf figures/rss_fig4_offset_budget.pdf figures/rss_fig5_tta.pdf figures/aligner_convergence.pdf"
case "$1" in
  pull) for f in $FILES; do [ -e "$TMP/$f" ] && cp "$TMP/$f" "$HERE/$f"; done
        git -C "$TMP" rev-parse HEAD > "$HERE/.overleaf_head"; echo "pulled";;
  push) # refuse to overwrite edits made on Overleaf since the last pull/push (pass "force" as $3 to override)
        if [ -f "$HERE/.overleaf_head" ] && [ "$(git -C "$TMP" rev-parse HEAD)" != "$(cat "$HERE/.overleaf_head")" ] && [ "$3" != force ]; then
          echo "Overleaf has new commits since the last sync:"; git -C "$TMP" log --oneline "$(cat "$HERE/.overleaf_head")..HEAD" | head; echo "run 'pull' first (or push ... force)"; rm -rf "$TMP"; exit 2; fi
        git -C "$TMP" rm -rq --ignore-unmatch .   # Overleaf ends up holding exactly $FILES
        for f in $FILES; do mkdir -p "$TMP/$(dirname "$f")"; cp "$HERE/$f" "$TMP/$f"; done
        (cd "$TMP" && git add -A && git commit -q -m "${2:-sync from AlignTac/paper}" && git push -q origin HEAD)
        git -C "$TMP" rev-parse HEAD > "$HERE/.overleaf_head"; echo "pushed";;
  *) echo "usage: $0 pull|push [message]"; exit 1;;
esac
rm -rf "$TMP"
