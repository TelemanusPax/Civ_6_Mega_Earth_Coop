# pictures for the page besides finals.sh: before/after partners, rig tests, bones
cd "$(dirname "$0")"
G='SHEET\|rror\|line '
python show.py usa.py "-52:5:223:8,0,95.6" --old --size 900x1240 --samples 56 --fine 1.3 --queue lead2 --shots "aim:0" --out now_rig 2>&1 | grep "$G" &
python skeleton.py usa "-10:3:232:3,0,105" --size 560x860 --out test_bones --queue lead3 2>&1 | grep "$G" &
wait
T="--old --size 560x860 --samples 48 --fine 1.3"
python show.py ottoman.py "-35:6:232:3,0,102" $T --shots "test:arms" --out test_arms --queue lead 2>&1 | grep "$G" &
python show.py lakota.py "-60:5:232:3,0,102" $T --shots "test:step" --out test_step --queue lead2 2>&1 | grep "$G\|TEST" &
python show.py russia.py "-48:6:232:0,0,102" $T --shots "test:kneel" --out test_kneel --queue lead3 2>&1 | grep "$G\|TEST" &
wait
python show.py qing.py "-30:5:232:3,0,102" $T --shots "test:turn" --out test_turn --queue lead 2>&1 | grep "$G"
echo EXTRAS DONE
