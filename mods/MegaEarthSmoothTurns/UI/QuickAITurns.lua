-- ===========================================================================
--	Mega Earth Co-op: Smooth Turns
--	Units move and fight in quick mode for the whole game, for every player, whatever their own options
--	say: the AI turns must not wait for hundreds of animations.
--	Quick mode is a locked value, as the game's own automated tests use it. Setting the value itself would
--	not do: the game copies it into the player's options a few seconds later. A locked value stays out of
--	the options and cannot be changed there. Leaving the game unlocks it, which brings back exactly what
--	the player had chosen, so their other games are not affected.
-- ===========================================================================
local SETTINGS = { "QuickMovement", "QuickCombat" };

local function Lock()
	for _, name in ipairs(SETTINGS) do
		UserConfiguration.SetLockedValue(name, true);
	end
end

local function Unlock()
	for _, name in ipairs(SETTINGS) do
		UserConfiguration.LockValue(name, false);
	end
end

ContextPtr:SetShutdown(Unlock);
Events.LocalPlayerTurnBegin.Add(Lock);	-- in case anything unlocked it
Lock();
print("[MegaEarth] Quick movement and combat are on for the whole game: "
	.. tostring(UserConfiguration.GetValue("QuickMovement")) .. ", " .. tostring(UserConfiguration.GetValue("QuickCombat")));
