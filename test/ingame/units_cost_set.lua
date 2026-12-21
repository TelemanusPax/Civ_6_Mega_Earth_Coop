-- Gameplay. Gold for player 0 and AMOUNT (replaced by the caller) of every strategic resource.
local p = Players[0];
p:GetTreasury():ChangeGoldBalance(100000);
local r = p:GetResources();
for row in GameInfo.Resources() do
	if row.ResourceClassType == "RESOURCECLASS_STRATEGIC" then r:ChangeResourceAmount(row.Index, AMOUNT - r:GetResourceAmount(row.Index)); end
end
return "gold " .. p:GetTreasury():GetGoldBalance();
