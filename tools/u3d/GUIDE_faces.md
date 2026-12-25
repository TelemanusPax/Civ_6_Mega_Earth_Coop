# Faces, hair and beards (kit/people.py, kit/hair.py, kit/head.py)

First version - it works now, names will stay; more tips follow.

```python
from kit import people, hats, skin
from kit.figure import Figure
f = Figure("Trained Band", "Musketman_ArmorA")
P = people.face("English", variant=3, age=34, hair="brown, to the collar", beard="short moustache")   # a Person
b = skin.Body("average", face=P.face)                    # body with the right neck
f.add(b.part.mat(P.skin), "body")                        # P.skin = "skin #c98f6d": also for limbs.hands(skin=P.skin), limbs.feet(skin=P.skin)
hat, cover = hats.make("tricorne")
f.add(hat, "hat", "Head")
P.put(f, cover=cover)                                    # head skin, eyes, lashes, brows, hair, beard
```
Short form when no nude body is needed: `P = people.put(f, "Akan", variant=3, hair="short", beard="none", cover=cover)`.

## people.face(people, variant=0, age=None, female=False, hair=None, beard=None, eyes=None, skin=None, hair_color=None, grey=None, paint=None, scar=None, look=None, **face)
- `people`: a group (below) or a nation, e.g. "Scottish", "Ashanti", "Sioux", "Quechua", "Gurkha", "Cossack". Different variants 0..9 (10..19 and so on too) are different persons; the same variant is always the same person.
- `age` in years (18-75). `female=True` for women. `skin`, `eyes`, `hair_color`: "#hex" as seen on screen.
- `hair`, `beard`: a name from the lists or free text from the design sheet ("black, greying, tied back"; "grizzled full beard"). Nothing given: what is usual for the people and the age.
- `grey` 0..1, `white` = colour of the grey hair, `recede` 0..1, `line` = hairline up in cm, `bald` 0..1, `length` = factor for the hair, `beard_length` = factor for the beard, `brows` = thickness, `freckles`, `flush` (red cheeks), `shadow` (shaved beard) 0..1.
- Every number of `head.FACE` can be given: `nose_h=1.2, nose_hump=.3, jaw_sq=.8, cheek=.5, lip_u=1.2, eye_open=.9, brow=.8` ...
- Gives a Person: `P.face` (for `skin.Body(face=...)`), `P.skin`, `P.hair`, `P.beard`, `P.hair_color`, `P.put(f, cover=None, hair=None, beard=None, look=(left, up))`.

## People
northwest european, german, iberian, italian-austrian, hungarian, russian-slavic, turkish-anatolian, north african, omani-swahili, persian, ethiopian-oromo, hausa-fulani, nupe-niger, akan, lunda-kongo, zulu, swahili coast, ovimbundu, kazakh, han chinese, manchu, japanese, korean, vietnamese, javanese-malay, bengali, north indian, rajput, sikh, pathan, baluch, gurkha, maori, plains native american, pacific northwest native, andean, mapuche, llanero, african american, anglo-american, brazilian african, brazilian european, brazilian mixed. Many names of nations are understood too (people.ALIAS).

## Hair (hair.STYLES)
none shaved bald cropped short tousled parted slick "swept back" "army 1914" "army 1945" "crew cut" titus wavy curly bowl moptop | shoulder cavalier queue wig victorian pandur cossack | coils "coils short" afro gofere cornrows "cornrow tails" twists dreadlocks oromo ringlets isicoco | chonmage "samurai loose" topknot qing "viet bun" joora | putiki braids "braids cloth" "braids plain" mohawk roach long mapuche "long tied" "andean plait" | "low bun" "high bun" plait plaits "crown plaits" bob "bob fringe" "victory rolls" ponytail

## Beards (hair.BEARDS)
none stubble "heavy stubble" | moustache chevron pencil walrus handlebar hungarian kaiser drooping horseshoe thin french | "soul patch" goatee "chin beard" vandyke imperial tuft wispy | "short boxed" short full "curly full" coiled square pointed long patriarch "chin curtain" "side whiskers" "mutton chops" "friendly chops" | pathan sikh arab ottoman

## Hats
Give the `cover` that `hats.make` / `headgear.make` return to `P.put(f, cover=cover)`: hair above that line is left out or pressed flat, knots and combs under the hat are left out.

## Good to know
- One person takes 1-3 s (long beards and coils up to 8 s). The first call after a change of head.py sculpts the shared head once (50 s), then it is read from build/u3d/cache/heads.
- Hair is made of real strands (Blender hair curves) that hang on the bone Head; long hair, plaits and long beards follow Neck and Ribcage too.
