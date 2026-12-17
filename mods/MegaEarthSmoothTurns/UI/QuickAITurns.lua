-- ===========================================================================
--	Mega Earth Co-op: Smooth Turns
--	While the computer players take their turns, units on this PC's screen move and fight in quick mode,
--	so the AI turns do not wait for hundreds of animations. When the player's own turn begins, their own
--	Quick Movement and Quick Combat settings are back, so their own units and the other player's units
--	move as they chose.
--	Quick mode is a locked value, as the game's own automated tests use it. Setting the value itself would
--	not do: the game copies it into the player's options a few seconds later. A locked value stays out of
--	the options, and unlocking it brings back exactly what the player had chosen.
--	Every PC in a multiplayer game plays the AI turns, and the next turn starts when the slowest PC is
--	done, so this counts on both PCs.
-- ===========================================================================
local SETTINGS = { "QuickMovement", "QuickCombat" };
local m_isQuick = false;

local function Unlock()
	for _, name in ipairs(SETTINGS) do
		UserConfiguration.LockValue(name, false);
	end
end

local function UseQuickMode()
	if not m_isQuick then
		m_isQuick = true;
		for _, name in ipairs(SETTINGS) do
			UserConfiguration.SetLockedValue(name, true);
		end
		print("[MegaEarth] Quick movement and combat while the computer players take their turns");
	end
end

local function UseOwnSettings()
	Unlock();
	if m_isQuick then
		m_isQuick = false;
		print("[MegaEarth] Own settings back: quick movement " .. tostring(UserConfiguration.GetValue("QuickMovement"))
			.. ", quick combat " .. tostring(UserConfiguration.GetValue("QuickCombat")));
	end
end

local function OnPlayerTurnActivated(playerID)
	local player = Players[playerID];
	if player and not player:IsHuman() then
		UseQuickMode();
	end
end

Events.PlayerTurnActivated.Add(OnPlayerTurnActivated);
Events.LocalPlayerTurnBegin.Add(UseOwnSettings);
ContextPtr:SetShutdown(Unlock);	-- leaving the game during the AI turns
Unlock();	-- left over if an earlier game of this session ended during the AI turns
