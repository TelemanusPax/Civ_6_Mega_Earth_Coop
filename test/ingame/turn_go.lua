-- MegaEarthGo(label, turns): plays turns as a person would: decides what is open, waits, ends the turn.
local W = MegaEarthWait;
if not W.seen then
	W.seen = true;
	Events.LocalPlayerTurnBegin.Add(function() W.ended = false; W.unblocked = false; W.due = Automation.GetTime() + 1.5; end);
	ContextPtr:SetUpdate(function(dt)
		PollCommand(dt, "InGame");
		W.frames = W.frames + 1;
		local now = Automation.GetTime();
		if W.todo and W.todo > 0 and not W.ended and Players[Game.GetLocalPlayer()]:IsTurnActive() and now > (W.due or 0) then
			if MegaEarthBlocker() ~= "NO_ENDTURN_BLOCKING" and (W.tries or 0) < 4 then
				W.tries = (W.tries or 0) + 1; pcall(MegaEarthUnblock); W.due = now + 0.7;
			else
				W.tries = 0; W.ended = true; W.todo = W.todo - 1;
				print("[MegaEarthTest] ENDING turn " .. Game.GetCurrentGameTurn() .. " blocker " .. MegaEarthBlocker());
				UI.RequestAction(ActionTypes.ACTION_ENDTURN, { REASON = "UserForced" });
			end
		end
	end);
end
W.left = 0;
function MegaEarthGo(label, turns) W.label = label; W.todo = turns; W.ended = false; W.tries = 0; W.due = 0; return Game.GetCurrentGameTurn() .. " " .. MegaEarthBlocker(); end
return "ok";
