-- Ends the player's turn whatever still waits for a decision, as a real click would after deciding everything.
function MegaEarthBlocker()
	local b = NotificationManager.GetFirstEndTurnBlocking(Game.GetLocalPlayer());
	for k, v in pairs(EndTurnBlockingTypes) do if v == b then return k; end end
	return tostring(b);
end
function MegaEarthUnblock()
	local me = Game.GetLocalPlayer();
	local p = Players[me];
	local b = MegaEarthBlocker();
	if b == "ENDTURN_BLOCKING_PRODUCTION" then
		for _, city in p:GetCities():Members() do
			local q = city:GetBuildQueue();
			if q:GetCurrentProductionTypeHash() == 0 then
				for _, name in ipairs({ "UNIT_WARRIOR", "UNIT_BUILDER", "UNIT_SCOUT", "UNIT_SETTLER", "UNIT_INFANTRY", "UNIT_MUSKETMAN", "BUILDING_MONUMENT", "BUILDING_GRANARY" }) do
					local u, bd = GameInfo.Units[name], GameInfo.Buildings[name];
					local h = (u or bd).Hash;
					if q:CanProduce(h, true) then
						local t = {};
						t[u and CityOperationTypes.PARAM_UNIT_TYPE or CityOperationTypes.PARAM_BUILDING_TYPE] = h;
						CityManager.RequestOperation(city, CityOperationTypes.BUILD, t);
						break;
					end
				end
			end
		end
	elseif b == "ENDTURN_BLOCKING_RESEARCH" then
		for t in GameInfo.Technologies() do
			if p:GetTechs():CanResearch(t.Index) then
				UI.RequestPlayerOperation(me, PlayerOperations.RESEARCH, { [PlayerOperations.PARAM_TECH_TYPE] = t.Hash, [PlayerOperations.PARAM_INSERT_MODE] = PlayerOperations.VALUE_EXCLUSIVE }); break;
			end
		end
	elseif string.find(b, "WORLD_CONGRESS") then
		UI.RequestPlayerOperation(me, PlayerOperations.WORLD_CONGRESS_LOOKED_AT_AVAILABLE, {});
		if b ~= "ENDTURN_BLOCKING_WORLD_CONGRESS_LOOK" then UI.RequestPlayerOperation(me, PlayerOperations.WORLD_CONGRESS_SUBMIT_TURN, {}); end
	elseif b == "ENDTURN_BLOCKING_CIVIC" then
		for t in GameInfo.Civics() do
			if p:GetCulture():CanProgress(t.Index) then
				UI.RequestPlayerOperation(me, PlayerOperations.PROGRESS_CIVIC, { [PlayerOperations.PARAM_CIVIC_TYPE] = t.Hash, [PlayerOperations.PARAM_INSERT_MODE] = PlayerOperations.VALUE_EXCLUSIVE }); break;
			end
		end
	end
	return b;
end
function MegaEarthEndTurn()
	local ok, e = pcall(MegaEarthUnblock); if not ok then print("[MegaEarthTest] unblock: " .. tostring(e)); end
	UI.RequestAction(ActionTypes.ACTION_ENDTURN, { REASON = "UserForced" });
end
function MegaEarthGo(label, turns) MegaEarthWait.label = label; MegaEarthWait.left = turns; local b = MegaEarthBlocker(); MegaEarthEndTurn(); MegaEarthWait.due = Automation.GetTime() + 1; return b; end
return MegaEarthBlocker();
