# How long a player waits for the other civilizations: bash test/bench.sh <label> <scenario.json> <turns>
# Starts the game fresh from the scenario's save with tools/dev_run.py, plays the turns like a person (no autoplay) and prints the wait of each one.
# test/ingame/turn_state.lua writes every unit and city into Lua.log each turn, so two runs can be compared: a faster turn must not change what the AI does.
cd "$(dirname "$0")/.."; mkdir -p build/bench; L=build/bench/$1.run.log; LL="$(cygpath "$LOCALAPPDATA")/Firaxis Games/Sid Meier's Civilization VI/Logs/Lua.log"
game() { python tools/dev_cmd.py InGame "$@"; }
ai() { game "return 'A'..tostring(Players[0]:IsTurnActive())..tostring(MegaEarthWait.todo)" | grep -q "Afalse0"; }      # true while the AI plays
done_() { grep " $1.\?$" "$LL" | grep -vE ": [0-2]\."; }                                                                   # finished waits; the first seconds of a human turn do not count
python -u tools/dev_run.py "$2" --minutes 60 > $L 2>&1 &
until grep -q "LOBBY OPEN" $L; do sleep 2; kill -0 $! 2>/dev/null || { tail -5 $L; exit 1; }; done; sleep 4
python tools/dev_cmd.py FrontEnd "GoTo(Step_PressReady) return 'ready'" | sed -n 2p
until grep -q "LOADED turn" $L; do sleep 2; done; sleep 5
for f in wait unblock go state; do game -f test/ingame/turn_$f.lua >/dev/null; done
for n in $(seq 1 $3); do
  game "return tostring(Players[0]:IsTurnActive())..MegaEarthGo('$1', 1)" >/dev/null
  for i in $(seq 1 60); do sleep .7; ai && sleep 2.5 && ai && break; done
  for i in $(seq 1 200); do [ $(done_ $1 | wc -l) -ge $n ] && break; sleep 1; done
  done_ $1 | tail -1 | cut -c32-; sleep 3
done
cp "$LL" build/bench/$1.lua.log; echo finished
