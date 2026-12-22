-- Siege units (Catapult, Trebuchet, Bombard, Artillery, Rocket Artillery, Domrey) shoot one tile further.
-- Ranged units, ranged ships and aircraft keep the game's own range (rolled back 2026-12-22: too strong).
UPDATE Units SET Range = Range + 1
WHERE Range > 0 AND Bombard > 0 AND PromotionClass = 'PROMOTION_CLASS_SIEGE';
