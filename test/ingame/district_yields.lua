-- Gameplay. Takes the resource from under each district for a moment: the yields of the tile must not change.
local same, out = 0, {};
for _, city in Players[0]:GetCities():Members() do
	for dy = -3, 3 do for dx = -3, 3 do
		local p = Map.GetPlotXYWithRangeCheck(city:GetX(), city:GetY(), dx, dy, 3);
		local resource, count = p and p:GetResourceType() or -1, p and p:GetResourceCount() or 0;
		if resource ~= -1 and p:GetOwner() == 0 and p:GetDistrictType() ~= -1 and not p:IsCity() then
			local function Yields() local y = {}; for row in GameInfo.Yields() do y[#y + 1] = p:GetYield(row.Index); end return table.concat(y, "/"); end
			local with = Yields();
			ResourceBuilder.SetResourceType(p, -1);
			local without = Yields();
			ResourceBuilder.SetResourceType(p, resource, count);
			if with == without then same = same + 1; else out[#out + 1] = GameInfo.Resources[resource].ResourceType .. "@" .. p:GetX() .. "," .. p:GetY() .. " with " .. with .. " without " .. without; end
		end
	end end
end
return same .. " tiles the same, " .. #out .. " different " .. table.concat(out, " | ");
