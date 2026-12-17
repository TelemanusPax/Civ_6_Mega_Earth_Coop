-- A game speed five times faster than Standard (CostMultiplier 100 -> 20).
INSERT INTO Types (Type, Kind) VALUES ('GAMESPEED_MEGATEST', 'KIND_GAMESPEED');
INSERT INTO GameSpeeds (GameSpeedType, Name, Description, CostMultiplier, CivicUnlockMaxCost, CivicUnlockPerTurnDrop, CivicUnlockMinCost)
VALUES ('GAMESPEED_MEGATEST', 'LOC_GAMESPEED_MEGATEST_NAME', 'LOC_GAMESPEED_MEGATEST_HELP', 20, 20, 2, 4);
INSERT INTO GameSpeed_Turns (GameSpeedType, MonthIncrement, TurnsPerIncrement)
	SELECT 'GAMESPEED_MEGATEST', MonthIncrement, TurnsPerIncrement FROM GameSpeed_Turns WHERE GameSpeedType = 'GAMESPEED_ONLINE';
INSERT INTO GameSpeed_Scalings (GameSpeedScalingType, GameSpeedType, ScalingType, DefaultCostMultiplier)
	SELECT REPLACE(GameSpeedScalingType, 'ONLINE', 'MEGATEST'), 'GAMESPEED_MEGATEST', ScalingType, DefaultCostMultiplier
	FROM GameSpeed_Scalings WHERE GameSpeedType = 'GAMESPEED_ONLINE';
INSERT INTO GameSpeed_Durations (GameSpeedScalingType, NumberOfTurnsOnStandard, NumberOfTurnsScaled)
	SELECT REPLACE(GameSpeedScalingType, 'ONLINE', 'MEGATEST'), NumberOfTurnsOnStandard, NumberOfTurnsScaled
	FROM GameSpeed_Durations WHERE GameSpeedScalingType LIKE 'ONLINE%';
