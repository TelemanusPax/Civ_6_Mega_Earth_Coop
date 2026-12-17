-- Cities never lose loyalty. Replaces "Disable Loyalty" by T1meLord.
--
-- The original added a hidden building to each city from a script that reacts to a screen event,
-- which is not safe in multiplayer. This uses the rule behind the Statue of Liberty instead, for
-- every city of every major civilization.

INSERT INTO Modifiers (ModifierId, ModifierType)
VALUES ('MEGAEARTH_CITIES_ALWAYS_LOYAL', 'MODIFIER_PLAYER_CITIES_ADJUST_ALWAYS_LOYAL');
INSERT INTO ModifierArguments (ModifierId, Name, Value) VALUES ('MEGAEARTH_CITIES_ALWAYS_LOYAL', 'AlwaysLoyal', 1);
INSERT INTO TraitModifiers (TraitType, ModifierId) VALUES ('TRAIT_LEADER_MAJOR_CIV', 'MEGAEARTH_CITIES_ALWAYS_LOYAL');
