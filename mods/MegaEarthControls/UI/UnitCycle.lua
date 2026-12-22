-- ===========================================================================
--	Mega Earth Co-op: cycle through your military units with the arrow keys
--
--	Right / Down    next active military unit (awake, not fortified, sleeping, on alert, healing or
--	                skipping; on your turn also with moves left)
--	Left / Up       previous one
--	Shift + arrow   the same through every military unit you own, land, sea and air, whatever it is doing
--
--	Works while the AI players move too: the camera goes to the unit and it is selected so its panel shows,
--	but it can only be given orders on your turn. Support units (rams, medics ...) and civilians are left out.
--	The order is fixed (oldest unit first) so going round never skips one; a short note shows where you are.
--
--	The arrow keys no longer move the camera in these games (W, A, S, D do). That is set again at every
--	game start and only in memory: the key bindings in the game's options are not changed.
-- ===========================================================================
local MILITARY = {
	FORMATION_CLASS_LAND_COMBAT = true,
	FORMATION_CLASS_NAVAL = true,
	FORMATION_CLASS_AIR = true,
};
local NOTE_SECONDS = 3;

local m_lastId = nil;		-- the unit shown last, to go on from it
local m_noteTime = 0;

local function IsMilitary( unit )
	local row = GameInfo.Units[unit:GetType()];
	return row ~= nil and MILITARY[row.FormationClass] == true;
end

local function IsOurTurn()
	local player = Players[Game.GetLocalPlayer()];
	return player ~= nil and player:IsTurnActive();
end

local function Status( unit )
	local activity = UnitManager.GetActivityType(unit);
	if activity == ActivityTypes.ACTIVITY_SLEEP then
		return unit:GetFortifyTurns() > 0 and "LOC_MEGAEARTH_CYCLE_FORTIFIED" or "LOC_MEGAEARTH_CYCLE_SLEEPING";
	elseif activity == ActivityTypes.ACTIVITY_HEAL then return "LOC_MEGAEARTH_CYCLE_HEALING";
	elseif activity == ActivityTypes.ACTIVITY_SENTRY then return "LOC_MEGAEARTH_CYCLE_ALERT";
	elseif activity == ActivityTypes.ACTIVITY_HOLD then return "LOC_MEGAEARTH_CYCLE_SKIPPING";
	elseif activity == ActivityTypes.ACTIVITY_INTERCEPT then return "LOC_MEGAEARTH_CYCLE_INTERCEPT";
	elseif activity ~= ActivityTypes.ACTIVITY_AWAKE and unit:GetFortifyTurns() > 0 then return "LOC_MEGAEARTH_CYCLE_FORTIFIED";
	end
	return nil;
end

local function IsActive( unit )
	if Status(unit) ~= nil then return false; end
	if IsOurTurn() then return unit:IsReadyToMove(); end
	return true;
end

-- The units to go through, oldest first.
local function Units( all )
	local list = {};
	local player = Players[Game.GetLocalPlayer()];
	if player == nil then return list; end
	for _, unit in player:GetUnits():Members() do
		if unit:GetX() >= 0 and IsMilitary(unit) and (all or IsActive(unit)) then
			table.insert(list, unit);
		end
	end
	table.sort(list, function( a, b ) return a:GetID() < b:GetID(); end);
	return list;
end

local function ShowNote( text )
	Controls.NoteText:SetText(text);
	Controls.Note:SetHide(false);
	Controls.Note:DoAutoSize();
	Controls.NoteBack:SetSizeVal(Controls.Note:GetSizeX() - 6, Controls.Note:GetSizeY() - 6);
	m_noteTime = NOTE_SECONDS;
end

local function Cycle( step, all )
	local list = Units(all);
	if #list == 0 then
		ShowNote(Locale.Lookup(all and "LOC_MEGAEARTH_CYCLE_NONE_ALL" or "LOC_MEGAEARTH_CYCLE_NONE"));
		return;
	end
	-- Go on from the selected unit, or the one shown last (it may have been left out since: then from where
	-- it would be in the order).
	local selected = UI.GetHeadSelectedUnit();
	local fromId = (selected ~= nil and selected:GetOwner() == Game.GetLocalPlayer()) and selected:GetID() or m_lastId;
	local index = nil;
	if fromId ~= nil then
		for i, unit in ipairs(list) do
			if unit:GetID() == fromId then index = i; break; end
		end
		if index == nil then
			-- Between two units of the list: count the place just before the next higher id.
			index = 0;
			for i, unit in ipairs(list) do
				if unit:GetID() < fromId then index = i; end
			end
			if step < 0 then index = index + 1; end
		end
	else
		index = step > 0 and 0 or 1;
	end
	index = ((index - 1 + step) % #list) + 1;
	local unit = list[index];
	m_lastId = unit:GetID();

	UI.DeselectAllUnits();
	UI.SelectUnit(unit);
	UI.LookAtPlot(unit:GetX(), unit:GetY());

	local name = Locale.Lookup(unit:GetName());
	local status = Status(unit);
	local health = unit:GetMaxDamage() - unit:GetDamage();
	local text = Locale.Lookup(all and "LOC_MEGAEARTH_CYCLE_NOTE_ALL" or "LOC_MEGAEARTH_CYCLE_NOTE", index, #list, name, health);
	if status ~= nil then text = text .. "  " .. Locale.Lookup(status); end
	if not IsOurTurn() then text = text .. "  " .. Locale.Lookup("LOC_MEGAEARTH_CYCLE_WAITING"); end
	ShowNote(text);
end

local STEPS = {
	[Keys.VK_RIGHT] = 1, [Keys.VK_DOWN] = 1,
	[Keys.VK_LEFT] = -1, [Keys.VK_UP] = -1,
};

local function OnInput( input )
	local message = input:GetMessageType();
	if message ~= KeyEvents.KeyDown and message ~= KeyEvents.KeyUp then return false; end
	local step = STEPS[input:GetKey()];
	if step == nil or input:IsControlDown() or input:IsAltDown() then return false; end
	-- Act once per press, on the way down; holding the key repeats it.
	if message == KeyEvents.KeyDown then Cycle(step, input:IsShiftDown()); end
	return true;
end

-- The arrow keys move the camera through the game's key bindings (CameraPanUp ...). Those bindings are taken
-- off the arrow keys for this game only; W, A, S, D are given the camera instead (UnitCycle keeps W, A, S, D
-- for panning even where the player's own bindings give them other actions, see OnWASD).
local PAN_ACTIONS = { "CameraPanUp", "CameraPanDown", "CameraPanLeft", "CameraPanRight" };
local ARROW_KEYS = {
	LOC_OPTIONS_KEY_UP = true, LOC_OPTIONS_KEY_DOWN = true, LOC_OPTIONS_KEY_LEFT = true, LOC_OPTIONS_KEY_RIGHT = true,
};

local function FreeArrowKeys()
	for _, name in ipairs(PAN_ACTIONS) do
		local action = Input.GetActionId(name);
		for index = 0, 1 do
			local key = Input.GetGestureDisplayString(action, index);
			for tag in pairs(ARROW_KEYS) do
				if key ~= nil and key == Locale.Lookup(tag) then
					Input.ClearGesture(action, index);
					print("[MegaEarth] " .. name .. " no longer on " .. key);
				end
			end
		end
	end
end

-- W, A, S, D move the camera. Done here, not with key bindings: the player's own bindings may give these keys
-- other actions (W opens the great works by default), and those are left alone; panning wins only while one of
-- these keys is held without Ctrl or Alt and no text box has the keyboard.
local PAN_KEYS = { [Keys.W] = { 0, 1 }, [Keys.S] = { 0, -1 }, [Keys.A] = { -1, 0 }, [Keys.D] = { 1, 0 } };
local m_held = {};
local m_panning = false;
local PAN_SPEED = 1;

-- Called on every key change and every frame while a key is held: the game's own edge panning sets the
-- camera's speed back to its own value when the mouse moves.
local function Pan()
	local x, y = 0, 0;
	for key, held in pairs(m_held) do
		if held then x = x + PAN_KEYS[key][1]; y = y + PAN_KEYS[key][2]; end
	end
	if x ~= 0 or y ~= 0 or m_panning then UI.PanMap(x * PAN_SPEED, y * PAN_SPEED); end
	m_panning = x ~= 0 or y ~= 0;
end

local function OnWASD( input )
	local message = input:GetMessageType();
	if message ~= KeyEvents.KeyDown and message ~= KeyEvents.KeyUp then return false; end
	local key = input:GetKey();
	if PAN_KEYS[key] == nil then return false; end
	if message == KeyEvents.KeyDown then
		if input:IsControlDown() or input:IsAltDown() then return false; end
		m_held[key] = true;
	else
		m_held[key] = false;
	end
	Pan();
	return true;
end

ContextPtr:SetInputHandler(function( input )
	return OnInput(input) or OnWASD(input);
end, true);

ContextPtr:SetUpdate(function( seconds )
	if m_panning then Pan(); end
	if m_noteTime > 0 then
		m_noteTime = m_noteTime - seconds;
		if m_noteTime <= 0 then Controls.Note:SetHide(true); end
	end
end);

Events.LoadGameViewStateDone.Add(FreeArrowKeys);
ContextPtr:SetHide(false);
print("[MegaEarth] Unit cycling with the arrow keys is on");
