-- Test only. Runs code from tools/dev_cmd.py in the gameplay state, where the rules can be changed
-- (reveal the map, give technologies, place districts). The screens can only look at them.
--
-- UI/MegaEarthCommandPoll.lua sends the code as a player command, like the game's own buttons do.
-- Code loaded from text takes the globals of the state that runs it, so the gameplay state has to
-- run it itself; calling a gameplay function from a screen would run it with the screen's globals.
local function OnCommand( playerID, parameters )
	local id = tostring(parameters.Id);
	local command, message = loadstring(parameters.Code or "");
	if command == nil then
		print("[CMD " .. id .. "] ERROR " .. tostring(message));
	else
		local ok, result = pcall(command);
		if not ok then
			print("[CMD " .. id .. "] ERROR " .. tostring(result));
		elseif result ~= nil then
			print("[CMD " .. id .. "] = " .. tostring(result));
		end
	end
	print("[CMD " .. id .. "] end");
end

GameEvents.MegaEarthTestCommand.Add(OnCommand);
print("[MegaEarthTest] gameplay script loaded");
