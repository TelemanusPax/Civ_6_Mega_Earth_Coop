-- Every unit with a ranged or bombard attack shoots one tile further: ranged units, siege units,
-- ranged and raider ships. Aircraft stay as they are.
UPDATE Units SET Range = Range + 1
WHERE Range > 0 AND (RangedCombat > 0 OR Bombard > 0) AND Domain <> 'DOMAIN_AIR';
