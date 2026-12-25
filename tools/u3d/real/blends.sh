# final Blender files: bash blends.sh names -> build/men/<name>.blend, then every point is checked for its bones (rigcheck.py)
cd "$(dirname "$0")"
for n in "$@"; do
  echo "== $n"
  python show.py $n.py "-10:3:236:3,0,107" --old --size 300x400 --samples 8 --shots "stand:0" --out blend_$n --queue ${Q:-lead3} --check --blend ../../../build/men/$n.blend 2>&1 | grep -v "^$" | grep "Saved\|rror"
done
B=$(python ../where.py blender)
for n in "$@"; do "$B" -b --factory-startup -P rigcheck.py -- "$(cygpath -m "$PWD/../../../build/men/$n.blend")" 2>&1 | grep "RIGCHECK\|rror"; done
echo BLENDS DONE
