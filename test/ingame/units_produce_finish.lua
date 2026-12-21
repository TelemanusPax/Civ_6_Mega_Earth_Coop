-- Gameplay. Finishes what player 0's capital is building. Output: its resource stock and unit count after.
local p = Players[0];
local city = p:GetCities():GetCapitalCity();
local q = city:GetBuildQueue();
local what = q:CurrentlyBuilding();
q:FinishProgress();
return "finished " .. tostring(what) .. " | units " .. p:GetUnits():GetCount();
