-- Every Builder has three times the charges it has in the normal game, after all bonuses.
-- All bonuses add up, so tripling the base and each bonus triples the total: 3 -> 9, 3 + 2 -> 15.
--
-- Military Engineers get three times their charges too: 2 -> 6, with Military Academy's bonus 4 -> 12.
-- Legions and others use the same effect with another requirement set and keep their charges.

UPDATE Units SET BuildCharges = BuildCharges * 3
WHERE UnitType = 'UNIT_BUILDER' OR UnitType IN (SELECT CivUniqueUnitType FROM UnitReplaces WHERE ReplacesUnitType = 'UNIT_BUILDER');

UPDATE ModifierArguments SET Value = CAST(Value * 3 AS INTEGER)
WHERE Name = 'Amount' AND ModifierId IN (
	SELECT m.ModifierId FROM Modifiers m JOIN DynamicModifiers d ON d.ModifierType = m.ModifierType
	WHERE d.EffectType = 'EFFECT_ADJUST_UNIT_BUILD_CHARGES' AND m.SubjectRequirementSetId = 'UNIT_IS_BUILDER');

UPDATE Units SET BuildCharges = BuildCharges * 3
WHERE UnitType = 'UNIT_MILITARY_ENGINEER' OR UnitType IN (SELECT CivUniqueUnitType FROM UnitReplaces WHERE ReplacesUnitType = 'UNIT_MILITARY_ENGINEER');

UPDATE ModifierArguments SET Value = CAST(Value * 3 AS INTEGER)
WHERE Name = 'Amount' AND ModifierId IN (
	SELECT m.ModifierId FROM Modifiers m JOIN DynamicModifiers d ON d.ModifierType = m.ModifierType
	WHERE d.EffectType = 'EFFECT_ADJUST_UNIT_BUILD_CHARGES' AND m.SubjectRequirementSetId = 'UNIT_IS_MILITARY_ENGINEER');
