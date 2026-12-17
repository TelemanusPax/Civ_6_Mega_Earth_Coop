-- Coasts never change. The sea only takes tiles that a map marks as "coastal lowland", so none are
-- marked any more: not by the game's own map scripts (this share) and not by the Mega Earth map,
-- which contains no lowland. Climate change itself stays: polar ice melts, and storms, river floods
-- and droughts get worse. Without lowland, the Flood Barrier cannot be built, because no city needs it.
UPDATE GlobalParameters SET Value = 0 WHERE Name = 'CLIMATE_CHANGE_PERCENT_COASTAL_LOWLANDS';
