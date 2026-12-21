-- Switches the wider sight of territory on or off for this game, on every PC in it, when the game loads.
--
-- The launcher's change to the game (tools/engine/rules/territory_sight.s) adds sight on the second ring of
-- tiles around a tile that changes owner, but only after this call. These two calls are its switch:
-- (0, 0) is on and (1, 0) is off; for the game itself both change the sight of a tile by nothing.
-- It runs before anything in the game changes owner, and a saved game keeps the setting it was started with.
local value = GameConfiguration.GetValue("MEGAEARTH_SIGHT");
local on = value == true or value == 1;
PlayersVisibility[0]:ChangeVisibilityCount(on and 0 or 1, 0);
print("MegaEarth territory sight " .. (on and "on" or "off"));
