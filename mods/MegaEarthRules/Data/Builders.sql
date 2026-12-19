-- Every Builder has three times the charges it has in the normal game, after all bonuses.
-- All bonuses add up, so tripling the base and each bonus triples the total: 3 -> 9, 3 + 2 -> 15.
--
-- Only bonuses that apply to Builders change. Military Engineers, Legions and others use the same
-- effect with another requirement set and keep their charges.

UPDATE Units SET BuildCharges = BuildCharges * 3
WHERE UnitType = 'UNIT_BUILDER' OR UnitType IN (SELECT CivUniqueUnitType FROM UnitReplaces WHERE ReplacesUnitType = 'UNIT_BUILDER');

UPDATE ModifierArguments SET Value = CAST(Value * 3 AS INTEGER)
WHERE Name = 'Amount' AND ModifierId IN (
	SELECT m.ModifierId FROM Modifiers m JOIN DynamicModifiers d ON d.ModifierType = m.ModifierType
	WHERE d.EffectType = 'EFFECT_ADJUST_UNIT_BUILD_CHARGES' AND m.SubjectRequirementSetId = 'UNIT_IS_BUILDER');
