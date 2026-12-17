-- The climate screen and the Civilopedia should not promise floods that never come.
-- The number of meters is a text, in every language.
UPDATE LocalizedText SET Text = '0' WHERE Tag LIKE 'LOC\_RANDOM\_EVENT\_SEA\_LEVEL\_RISE_\_DESCRIPTION' ESCAPE '\';

INSERT OR REPLACE INTO LocalizedText (Language, Tag, Text) VALUES
('en_US', 'LOC_CLIMATE_SEA_LEVEL_RISE_DESCRIPTION_TOOLTIP', 'SEA LEVEL[NEWLINE][NEWLINE]The sea level never changes in this game, so no land will be lost.'),
('en_US', 'LOC_CLIMATE_SEA_LEVEL_RISES_NUM_TOOLTIP', 'The sea level does not change'),
('en_US', 'LOC_CLIMATE_TILES_AT_OR_BELOW_FLOOD_TOOLTIP', ' '),
('en_US', 'LOC_CLIMATE_TILES_AT_OR_BELOW_SUBMERGE_TOOLTIP', ' '),
('en_US', 'LOC_CLIMATE_SEA_LEVEL_RISE_ALERT_TOOLTIP', 'The climate has recently changed. The sea level has not.'),
('en_US', 'LOC_CLIMATE_SEA_LEVEL_RISE_X_TURNS', 'Next climate change phase expected in {1_Turns} turns.'),
('en_US', 'LOC_CLIMATE_POLAR_ICE_MELT_DESCRIPTION_TOOLTIP', 'POLAR ICE MELT[NEWLINE][NEWLINE]Climate change impacts the number of Polar Ice tiles lost.[NEWLINE][NEWLINE]Melted Polar Ice tiles may open advantageous naval passageways. The sea level does not rise.'),
('en_US', 'LOC_TUTORIAL_FIRST_CLIMATE_CHANGE', 'The world is warming, and there may be serious consequences to come. Some polar ice has melted. The sea level does not rise in this game, but climate change will lead to worsening and more frequent storms and droughts that can even strip the land of earlier fertility gains. You can see information about the world''s climate on the Climate Screen at any time.'),
('en_US', 'LOC_BUILDING_FLOOD_BARRIER_DESCRIPTION', 'Not needed: the sea level never rises in this game, so there are no Coastal Lowland tiles to protect. It cannot be built.'),
('en_US', 'LOC_BUILDING_FLOOD_BARRIER_ALT_DESCRIPTION', 'Not needed: the sea level never rises in this game, so there are no Coastal Lowland tiles to protect. It cannot be built.'),
('en_US', 'LOC_PEDIA_CONCEPTS_PAGE_ENVIRONMENTAL_EFFECTS_CHAPTER_CLIMATE_CHANGE_PARA_1', 'As the game progresses through the eras, Civilizations will discover Power and Consumable Resources. Using Consumable Resources to provide Power will produce CO2. As more CO2 is produced, polar ice will begin to melt.'),
('en_US', 'LOC_PEDIA_CONCEPTS_PAGE_ENVIRONMENTAL_EFFECTS_CHAPTER_CLIMATE_CHANGE_PARA_2', 'The sea level never rises in this game. Coasts stay as they are, whatever happens to the climate.'),
('en_US', 'LOC_PEDIA_CONCEPTS_PAGE_ENVIRONMENTAL_EFFECTS_CHAPTER_CLIMATE_CHANGE_PARA_3', 'Each level of global CO2 that is reached melts more polar ice, which can open new passages for ships.');
