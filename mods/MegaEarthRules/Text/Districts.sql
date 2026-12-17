INSERT OR REPLACE INTO LocalizedText (Language, Tag, Text)
VALUES ('en_US', 'LOC_MEGAEARTH_REMOVE_DISTRICT_DESCRIPTION', 'Removes this district and its buildings from the city when the project is finished. The tile can be used again.');

-- "Remove Campus", "Remove Harbor" and so on, from the game's own names of the districts.
INSERT OR REPLACE INTO LocalizedText (Language, Tag, Text)
SELECT 'en_US', 'LOC_MEGAEARTH_REMOVE_' || Tag, 'Remove ' || Text
FROM LocalizedText WHERE Language = 'en_US' AND Tag LIKE 'LOC\_DISTRICT\_%\_NAME' ESCAPE '\';
