-- Test only. Runs the Lua code that tools/dev_cmd.py writes into MegaEarthCommand.lua while the game is open.
local m_wait = 0;
local m_last = nil;

function PollCommand( deltaTime, context )
	m_wait = m_wait - deltaTime;
	if m_wait > 0 then return; end
	m_wait = 1;
	MegaEarthCommand = nil;
	include("MegaEarthCommand");
	local command = MegaEarthCommand;
	if command == nil or command.Id == m_last then return; end
	if command.Context == "Gameplay" and context == "InGame" then
		-- Scripts/MegaEarthTestGameplay.lua runs it and prints the result and the end.
		m_last = command.Id;
		print("[CMD " .. command.Id .. "] begin");
		local player = Game.GetLocalPlayer();
		if player == nil or player < 0 then
			print("[CMD " .. command.Id .. "] ERROR no player has the turn here, for example during autoplay");
			print("[CMD " .. command.Id .. "] end");
		else
			UI.RequestPlayerOperation(player, PlayerOperations.EXECUTE_SCRIPT,
				{ OnStart = "MegaEarthTestCommand", Id = command.Id, Code = command.Code });
		end
		return;
	elseif command.Context ~= context then
		return;
	end
	local run, message = loadstring(command.Code);
	if run == nil then
		run = function() error(message); end
	end
	m_last = command.Id;
	print("[CMD " .. command.Id .. "] begin");
	local ok, result = pcall(run);
	if not ok then
		print("[CMD " .. command.Id .. "] ERROR " .. tostring(result));
	elseif result ~= nil then
		print("[CMD " .. command.Id .. "] = " .. tostring(result));
	end
	print("[CMD " .. command.Id .. "] end");
end
