# How a unit is made here (from scratch, by reference)

Nothing is downloaded: no scans, no asset packs, no texture libraries. Everything is computed from measurements and
from the reference picture of the unit (`tools/units/ref/<CIV>_<SLOT>.jpg`). The one thing that was not drawn here is the
bare body mesh: it comes from the free MakeHuman project (CC0, `real/body.xz`), and it is only the starting point (its face
is replaced by measured proportions, its skin, eyes and hair are ours).

The five finished men in `real/men/` are the worked examples. A new unit is a new recipe of 60 to 180 lines, not a new
way of working.

## The nine rules

1. **Reference first.** Before any shape: write down in centimetres what the picture shows (height of belt and hem, width
   of straps, number of buttons, length of the weapon). A soldier of 176.5 cm is the ruler. What the picture does not
   show (back, soles, inside) comes from regulations, museum pieces and other units of the same people.
2. **Measure, never guess.** Faces from tables of head measures, hands from the joints, belts from the waist that is
   really there. If a number was guessed, look at it in clay from three sides before going on.
3. **Grey clay before colour.** Colour hides bad shape. `relief.py` gives a clay picture in seconds without Blender.
4. **Biggest error first.** Silhouette, then proportion, then folds, then seams, then surface.
5. **Look from all sides, always also from behind and at the feet, the waist, the shoulders and the hands.** Every error
   that the user found was there.
6. **Cloth falls, it is not modelled.** A garment starts as a shell round the body, gets a little more cloth than the
   body needs in the right places, and is dropped by the simulator (`craft.cpp`). Then it is worn in: the man moves from
   the rest pose into the pose he stands in and the cloth goes with him.
7. **Nothing is mirrored, nothing is paper-thin.** Every hem has thickness and a rolled edge, every strap presses into
   the cloth below it.
8. **Real things are built like real things.** A boot needs a last, a collar is sewn to the edge of the coat, a belt
   goes round everything that lies below it, a hand closes until the finger touches the handle.
9. **Someone else judges.** A fresh pair of eyes gets reference and picture without being told what was changed.

## Order of work for a person

| Step | File | What comes out |
|---|---|---|
| 1. Face and body | `persons.py`, `face.py`, `mh.py` | `heads.json`: measures of his people plus his own deviations in mm |
| 2. Into our skeleton | `human.py`, `fit.py` | body in the rest pose, weights for bones with the game's names |
| 3. Poses | `things.py`, `posing.py`, `grasp.py`, `stand.py` | natural stance, weapon in both hands, fingers closed; `real/poses/<name>.npz` |
| 4. Shoes | `gear.boots`, `gear.slippers`, `men/lakota.py: solid_shoe` | shoe on a last, foot inside it cut away |
| 5. Clothes from inside to outside | `patterns.py` (trousers, breeches, leggings, coat, skirt) | cloth that fell and was worn in |
| 6. Straps, belts, collars | `gear.py` (sash, belt, tuck, press, collar) | pressed into the cloth, before the coat is finished |
| 7. Cutting and thickness | `patterns.finish_coat`, `Piece.cut`, `Piece.layer` | hems, linings, neck lines |
| 8. Trimmings | `gear.py`, `trims.py`, `pattern.py` | piping, buttons, scales, beads, fringes, woven figures |
| 9. Hat, weapon | `hatter.py`, `kit/` | hat made to measure, weapon from drawings with real length and calibre |
| 10. Hair | `groom.py` | strands with layers, locks and single loose hairs |
| 11. Skeleton | `dress.py: bind, details, stood` | the bones with the game's names plus one for every finger joint, both eyes and the weapon |
| 12. Check | `relief.py`, `posed.py`, `waist.py`, `tangle.py`, `rigtest.py` | no tears, no holes, no roll above the belt, no point without weight |

All commands run in `tools/u3d/real`. What they make lands in `build/u3d` (pictures in `build/u3d/look`), which git ignores.

```
python persons.py                         faces again (only after changing measures)
python things.py                          the weapons of all men that were built on this PC, for the pose solver
python stand.py usa                       poses again (a minute and a half)
python posed.py usa stand "0:2:205:6,0,92/-60:5:34:h:R" out.png      bare body, fingers and weapon in clay, h:R looks at the right hand
python men/usa.py                         makes the man (1.5 to 4 minutes)
python relief.py usa coat "-20:25:15:3,-9,149" out.png        clay in seconds
python show.py usa.py "front,side,back" --old --shots "stand:0" --out NAME       picture
python show.py usa.py "front" --old --shots "test:kneel"                         rig test
python skeleton.py usa "-10:3:232:3,0,97/80:3:232:3,0,97"                       the bones laid over the picture
bash finals.sh usa && python contact.py usa                                      the nine final pictures (front, sides, back, face, hands, waist, feet, heels), on one sheet
python film.py usa turn                                                          he turns once (frames itself round man and weapon)
bash blends.sh usa                                                               saves build/men/usa.blend and checks every point for its bones
python lineup.py --new                                                           all men side by side in one light
python present.py                                                                the page with old picture, film and close-ups
```

**A new man** needs a pose before his clothes can fall, and his clothes before his pose can be solved. So: write `men/<name>.py` with the pose of somebody who
stands alike (`Man(shape, hands, ("usa", "stand"))`) and build it; add him to `HEAD` and `MEN` in `stand.py` and his belt height to `MEN` in `waist.py`;
`python things.py <name>`, `python stand.py <name>`; then put his own name into the recipe and build it again.

**A man is finished when** `waist.py`, `blends.sh` and the build log are clean (no "TORN", hardly anything "caught"), the four rig tests (arms lifted,
long step, kneeling, turned) show no skin through cloth and no cloth through cloth, and somebody else has compared him with the old picture.
Then he is shown at once: a picture before the next round of polishing, not after it.

## Skeleton and poses (this is where the second versions failed)

**Why shoulders looked popped and hands wrung.** The skeleton of the game's musketeer was made for its own cartoon figures: upper
arms 19 percent and forearms 12 percent too long for a real man, the shoulder joint 2 to 4 cm outside the shoulder, the hip
joint 5 cm too low, the ankle 7 cm too high. A realistic body bent into it gets stretched arms, and in the game's shooting clip the
hands land beside the weapon.

**So the men have a skeleton of their own** (`human.py`, rig name `Human`): the same bone names, parents and directions as in the
game, but every joint where a body of 176.5 cm has it (upper arm 28.0, forearm 27.0). Civilization VI accepts own skeletons
together with own animations, so the game's clips are carried over later as turns of the joints, with hands and feet brought to
their places afterwards.

**A pose is worked out, not posed by hand** (`stand.py`, one short function per man):

1. Look at the reference: where is the weapon, which hand is where, what do the elbows do.
2. Legs, trunk and head are a few angles. A leg turns as one piece from the hip, the knee looks over the toes, the foot lies flat.
3. The weapon is laid where the picture has it. For each hand only the place on the weapon is given and from which side it comes.
4. `posing.Scene` moves weapon, hands, elbows and shoulders until everything is as comfortable as it can be: straight wrists,
   hanging elbows, low shoulders, no arm inside the coat, no string through the arm. If an angle in the printed line looks wrong
   (wrist over 40, forearm over 75 degrees), the hand lies on the wrong side of the weapon: change the side, not the limits.
5. `grasp.py` closes the hand like a living one: the weapon lies at the roots of the fingers, all joints curl at once, what touches
   stops, the joints beyond go on, the thumb comes last.
6. The turn of a hand is spread along the forearm (12, 45, 80 percent), that of the upper arm along the arm: no wrung skin or sleeve.

Aiming is solved the other way round (`stand.sights`): the butt sits in the hollow of the shoulder, the barrel is level, then neck and
head bend until the right eye looks along it. The hanging elbow of modern shooters does not work with a straight stock; the drill
books of the 1860s ask for the right elbow as high as the shoulder.

## Proportions of the lower half (this is where the first versions failed)

For a man of 176.5 cm: crotch 83 to 86, hip joint 89 to 92, middle of the knee 48 to 51, ankle bone 7 to 8, foot 26.8 long
(29 to 30 with a boot), ankles 22 to 24 apart when he stands at ease, toes 10 to 18 degrees outwards.

**Why feet looked wrung.** The game's own idle clips turn thigh, shin and foot 30 to 40 degrees against each other. The
game hides it, because its figures are two centimetres tall on the screen. On a realistic figure it looks like a broken
ankle. **When the game's clips are put on these men later, the twist has to be spread over hip and thigh** or the feet will look
wrung again.

## Cloth: numbers that work

- Room (air between body and cloth) .3 to 1.5 cm. Surplus only where folds belong: in the elbow, behind the knee, on top of the
  shoe. Surplus everywhere looks like crumpled paper.
- **Never surplus above a belt.** It gathers into a roll round the waist that the user saw at once. Such surplus comes by itself: in
  the pattern the arms are held out, and when they come down 15 to 20 percent of the length between belt and chest is too much. So
  the coat is drawn down under the belt after it was worn in, as a soldier does it (`Shell.straighten`; `patterns.coat(draw=)`: .003
  tailored, .008 loose, more makes a blouse). Check with `waist.py`: between the belt and the chest no cloth may stand out more than
  half a centimetre (tailored) or one and a half (loose) beyond the straight line.
- **Padding must not end with an edge.** It fades out down the sleeve and above the belt inside the distance grid
  (`craft.Dist.join(fade=(z0, z1, gone))`), or it shows as a ragged ledge across the shoulder as soon as the arm goes forward. Never
  bend a dummy surface inwards to make it vanish: it folds through itself, inside and outside change places and the cloth flutters
  ("!! TORN" in the log; a good fall ends with less than 1 cm/s).
- **Nothing under a skirt may end with an edge either.** Two causes of the same fault, a row of small dents straight across the folds
  behind: the smooth surface round the legs (`hull`) ended at 84 cm, and the room of the coat jumped where its body becomes the skirt.
  Both now run out over a hand's breadth or more. Look for it in clay from behind, at 170 to 180 degrees, 50 cm tall.
- **Bent elbows and knees.** Bones only turn the flesh, so in the crook both sides overlap; cloth that is pressed in there slips
  through itself and shows holes and tongues. The dummy therefore gets a rounded web in the crook (`tangle.crooks`), the pose is
  reached in 14 small steps, and what is still crossed is ironed apart afterwards (`Shell.apart`). `python tangle.py usa` counts what is
  left.
- **No hard limits.** Every rule of the kind "only above 128 cm" tears a row of the cloth. Let it fade with `step(...)`.
- Stiffness `bend`: loose cotton 80, uniform wool 90 to 250, heavy coat 600 to 900, cuffs and leather from 2500.
- Friction .6 to .7. Belt line, wrists and what lies under a collar are held fast; `Shell.calm` evens the step
  between held and falling cloth.
- Worn in: weight and stiffness both times .3, time step 1/1300. The folds stay the same, but the cloth stretches only 12
  percent (a chain of N links of length L gives way by N g dt² / L).
- Straight trousers (19th century): `cut=` radius of the hem. Without it they become narrow like tights.
- What hangs over folds (apron, chaps) falls on `drum()`: a taut surface over the crests, otherwise it catches in them.
- A garment under another one gets `unseen()`: what nobody sees is cut away, so it cannot come through. Trousers under the skirt of a
  coat also take the weights of the skirt at their upper end (`trims.hidden`), or the thigh comes through the hem in a long step.
- Trousers over a shoe: the shoe is cut a little above the hem and drawn in there (`under(shoe, leg, 2)`), then the leg is lifted off
  the heel as he stands (`trims.clear(leg, shoe, .3, man=m, soft=10)`; low shoes: their outer side alone, `q.body`). Look from behind.
- **Edges are what an eye takes for real.** Hems of trousers and coats are turned up, a little thicker and stitched (`hemmed`, drawn by the
  material through its `seams`). The simulator leaves hems in points: `Shell.hems` lays the edge of a trouser leg in one soft line, 7 to 8 cm
  over the ground on the instep and 2 to 3 cm at the heel, round the shoe and no wider than the leg above it.
- **Sleeves** come out of the simulation as boxes at the elbow and funnels at the hand. `Shell.ended` rounds the elbow and lets the end
  of the sleeve hang down until it lies on the wrist. Small dents that the distance grid leaves on cuffs are ironed out
  (`Shell.ironed`: smooths what is smaller than two centimetres and keeps the folds).
- **Trousers in boots** bag over the rim in front and at the sides; the rim itself stands 1.6 cm lower there, so that it cannot come
  through when the knee bends. Behind the knee the cloth goes in over the full height of the boot. Drawing the bag down by force made holes.
- **High boots do not fall.** Leather that is dropped collapses at the ankle. They are designed: a tube, one smooth curve over the instep, and
  the creases that walking presses into the ankle (`boots(soft=.5)`). The heel of the last lies straight under the ankle, not under
  the ball of the foot.
- **Patterns lie along the cloth, not in the picture plane.** Beadwork and figures that are measured across the front view smear into
  streaks where the chest turns to the side: measure the way along the surface (`trims.across`), or let the figure fade out there (`silk(patch=1)`).
- Whatever is stiff and flat on cloth or a belt (plaques, badges) is laid on with its real slope (`trims.lie`), or an edge sinks in.
- Ribbons end behind the belt: cut off what stands above its lower edge. A tied ribbon on the chest is a `panel` of the coat.
- A slit skirt: below the sewn part each half goes fully with its own leg (`open_`), the two edges are held side by side only while
  the cloth is worn in (`twins`). Layers that lie on each other take their weights from the same height.
- Thickness and trimmings are laid along the normals of the standing pose (`Pose.normals`): in the rest pose the folds are tighter
  and a hem would turn inside out in them.
- A belt leans with the hips under it; upright bands stand off the cloth at their upper edge.

## Weights

Four bones per point at most, sum 1. Skirts go with the thighs (`follow`), the neck of a coat goes with the ribcage
(`yoke`), a flap under a skirt takes the skirt's weights (`wear_with`), skin under hair goes with the skull, things
that lie on the skin take the skin's weights (`skin_weights`), a foot in a low shoe goes with the foot and not the shin.
A loose cloth in front of the legs (breechcloth, apron) goes with each leg on its own side: `follow(half=4)`, the same number as the
skirt above it. If both legs share it over its whole width, the thigh comes through in a stride. The cloth behind is the opposite: there
both legs share it (`half=11`), or it breaks down the middle and comes through the shirt. Look at `test:step` from the front and from behind.
What hangs from a belt keeps its loops on the belt; only the thing itself stands off (`worn(gap=, bulge=)`), so that a saber finds room
behind a bow case.

## Pictures

Soft light like a portrait photographer (`studio2.stage`), AgX, 40 to 64 samples and `--fine 1.5` (render larger, then
shrink: seams and weave become clean). Skin under .8 blood, eyes with one highlight. Dark cloth looks moulded when it only has
folds: wool needs nap, lint and a rough sheen in its own colour, old silk is matte (`silk(matte=.8)`).

## Horses, guns, ships, vehicles

The same way: reference → measures → one profile or cross section after the other (`sew.loft`, `sew.lathe`, `kit/`) → layers with
thickness → the parts that people overlook (rivets, seams, ropes with sag, wear on edges) → clay from all sides → colour.
Weapons are built from drawings with real calibre and length (`kit/firearm.py`, `kit/blade.py`); hard surfaces get
bevelled edges, because no real edge is sharp. Ropes and flags hang by the same simulator as clothes.

## What has to happen when a unit goes into the game

1. These are master models (1.3 to 2.4 million points). For the game they are reduced in steps and their detail is baked into
   normal, colour and gloss maps. Aim for 1 to 5 MB per unit, like the game's own; `docs/HANDOFF.md` says why and how the units reach the players.
2. The finger bones collapse into the hand, the eye bones into the head.
3. Hair becomes strips with alpha.
4. The figure keeps its own skeleton. The game's clips are carried over as turns of the joints, hands and feet are brought back to
   the weapon and the ground, and the twist of the legs is spread as described above; then they are exported as own animations.
