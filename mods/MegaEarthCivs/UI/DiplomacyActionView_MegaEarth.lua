-- ===========================================================================
--	Mega Earth Co-op: diplomacy screen for leaders with a painting
--
--	The game shows a 3D figure for every leader, and somebody else's if a leader has none. For leaders with a
--	painting (DiplomacyInfo.BackgroundImage) this file answers the calls that concern the figure. The rest of the
--	screen is the game's own, which is why its code is not changed but only sees these two tables instead of the
--	real ones.
-- ===========================================================================
local RealEvents, RealUI = Events, UI;
local m_painting = nil;		-- the leader whose painting is on the screen
local m_figure = false;		-- a 3D leader is on the screen

local function HasPainting(leaderType)
	local info = leaderType ~= nil and GameInfo.DiplomacyInfo[leaderType] or nil;
	return info ~= nil and info.BackgroundImage ~= nil;
end

local function HidePainting()
	if m_painting ~= nil then
		m_painting = nil;
		LuaEvents.MegaEarth_HidePainting();
	end
end

Events = setmetatable({
	ShowLeaderScreen = function(leaderType, isLocalPlayer)
		if not HasPainting(leaderType) then
			HidePainting();
			m_figure = true;
			RealEvents.ShowLeaderScreen(leaderType, isLocalPlayer);
			return;
		end
		if m_figure then
			m_figure = false;
			RealEvents.HideLeaderScreen();
		end
		m_painting = leaderType;
		LuaEvents.MegaEarth_ShowPainting(leaderType);
	end,
	HideLeaderScreen = function()
		HidePainting();
		if m_figure then
			m_figure = false;
			RealEvents.HideLeaderScreen();
		end
	end,
}, { __index = RealEvents });

UI = setmetatable({
	-- With false, the first words of a leader come as text with the usual answers, not as a film.
	IsPlayersLeaderAnimated = function(playerID)
		local config = PlayerConfigurations[playerID];
		if config ~= nil and HasPainting(config:GetLeaderTypeName()) then return false; end
		return RealUI.IsPlayersLeaderAnimated(playerID);
	end,
	PlayLeaderAnimation = function(...)
		if m_painting == nil then return RealUI.PlayLeaderAnimation(...); end
	end,
	PlayLeaderSceneEffect = function(...)
		if m_painting == nil then return RealUI.PlayLeaderSceneEffect(...); end
	end,
}, { __index = RealUI });

include("DiplomacyActionView_Expansion2");

LuaEvents.MegaEarth_PaintingShown.Add(function()
	if m_painting ~= nil then OnLeaderLoaded(); end
end);
