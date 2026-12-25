# Clothes of the Ottomans, Persia, Afghanistan, the Kazakh steppe, Oman and Zanzibar, 1450-1930 (`kit/wear_islam.py`)

Read GUIDE_soldier.md first; units as in GUIDE_clothes.md (looseness and widths in cm, heights as names or units, angles 0 front, 90 left).
All functions take a `Soldier` or an `Outfit` as first argument and return the `Cloth`, so you can add trims to it. Dress from the inside to the outside.

## Fastest way: a whole man by name
```python
"""PERSIA_LI Sarbaz: infantry of Abbas Mirza, 1815"""
from kit.soldier import *
from kit import gear, wear_islam as W

def build():
    s = W.man("sarbaz", variant=2, age=30)                      # person, dress, hat, shoes, weapon in the hand
    gear.hang(s, "canteen wood", 80, 7.4)                       # what you add yourself
    return s.done("dry", anim="ready")
```
- `W.man(name, label=None, weapon=True, hat=True, shoes=True, dress={...}, **person)`: `person` = options of `Soldier` (fights, who, variant, age, build, beard, hair ...), `dress` = other colours or pieces (the options in the table), `weapon=False` for empty hands, `hat=("fez", dict(color="#8e2320"))`, `shoes=("riding boot", "#2a1810")`.
- `W.wear(s, name, hat=True, shoes=True, **dress)` puts the dress on your own Soldier or Outfit and returns `{piece: Cloth}` (the pieces of `man()` are in `s.worn`): `c = W.wear(s, "janissary")["coat"]; s.trim(c, "hem", "gold", 1)`.
- Riders: `s = W.man("qizilbash"); s.done(); return mounted(h, s, "dry")`. Crews: `W.man("topcu", fights="crew_right")`.

(being rewritten)
