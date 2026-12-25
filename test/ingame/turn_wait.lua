-- Plays turns as a real human (no AI autoplay) and measures what the player waits for:
-- from the moment the last human ends the turn to the moment a human can play again.

MegaEarthWait = { left = 0, list = {} };
local W = MegaEarthWait;
local clock = Automation.GetTime;
local names = { "UnitMoved", "Combat" };
local n = {};
if not W then return end for _, name in ipairs(names) do n[name] = 0; Events[name].Add(function() n[name] = n[name] + 1; end); end
W.frames = 0;
function MegaEarthEndTurn()
	if MegaEarthUnblock then
		local b = MegaEarthUnblock();
		W.blocker = b;
	end
	UI.RequestAction(ActionTypes.ACTION_ENDTURN, { REASON = "UserForced" });
end
Events.LocalPlayerTurnEnd.Add(function()
	W.start = clock(); W.frames = 0; for _, name in ipairs(names) do n[name] = 0; end
end);
Events.TurnBegin.Add(function() if W.start then W.begin = clock() - W.start; end end);
Events.LocalPlayerTurnBegin.Add(function()
	if not W.start then return; end
	local s = clock() - W.start; W.start = nil; if s < 3 and W.todo then W.todo = W.todo + 1; end
	print(string.format("[MegaEarthTest] WAIT turn %d: %.2fs (end of turn %.2fs), %d frames, %d moves, %d combats, %s", Game.GetCurrentGameTurn(), s, W.begin or -1,
		W.frames, n.UnitMoved, n.Combat, tostring(W.label)));
	W.left = W.left - 1; W.due = clock() + 2;
end);
ContextPtr:SetUpdate(function(dt)
	PollCommand(dt, "InGame");
	W.frames = W.frames + 1;
	if W.due and W.left > 0 and clock() > W.due then W.due = clock() + 5; MegaEarthEndTurn(); end
end);
return "installed";
