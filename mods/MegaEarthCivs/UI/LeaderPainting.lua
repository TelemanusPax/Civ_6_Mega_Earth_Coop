-- ===========================================================================
--	Mega Earth Co-op: the paintings of a leader on the diplomacy screen
--
--	The leaders of this mod have paintings instead of a 3D figure. DiplomacyActionView_MegaEarth.lua asks
--	for them here. The wall (DiplomacyInfo.BackgroundImage, 1920 x 1080) covers the screen in any shape. On it hangs
--	one painting of the leader, in the middle of the room beside the panel, in a tall or in a wide frame
--	(MegaEarthPaintings.lua, written by tools/build_civs.py).
--	The paintings take turns in a random order, which goes on where it was when the leader is opened again,
--	so another painting hangs each time.
--	This is only a picture on this player's screen: the other player may well see another painting.
--	The answer comes one frame later, as with a 3D leader, because the screen is not ready before that.
-- ===========================================================================
include("MegaEarthPaintings");

local WALL_WIDTH, WALL_HEIGHT = 1920, 1080;
local PANEL_WIDTH = 590;	-- the list of leaders and the panel on the left; they have the same size on every screen
local MARGIN = 16;			-- between the frame and the edges
local PART = 0.59;			-- how much of the room beside the panel the frame takes; 1 fills it
local SECONDS_EACH = 10;	-- from one painting to the next
local SECONDS_FADE = 1.2;
local SECONDS_LOAD = 0.3;	-- a new picture gets this long to load before it fades in

local HANGERS = {
	Lower = { Top = Controls.Lower, Picture = Controls.LowerPicture, Frame = Controls.LowerFrame },
	Upper = { Top = Controls.Upper, Picture = Controls.UpperPicture, Frame = Controls.UpperFrame },
};

local m_answer = false;
local m_isInScene = false;
local m_paintings = nil;	-- those of the leader on the screen
local m_leader = nil;
local m_orders = {};		-- for each leader: the paintings still to come
local m_last = {};			-- for each leader: the painting that hung last
local m_time = 0;
local m_isUpper = false;	-- the painting that hangs is in Upper, not in Lower
local m_isChanging = false;

-- The game starts every session with the same random numbers. Skipping some of them, depending on the clock, gives
-- another order each time.
for i = 1, (os.time() + math.floor(os.clock() * 7)) % 997 do math.random(); end

-- A new random order as soon as the old one is used up. The same painting never comes twice in a row.
local function NextPainting()
	local order = m_orders[m_leader];
	if order == nil or #order == 0 then
		order = {};
		for i, painting in ipairs(m_paintings) do
			table.insert(order, math.random(i), painting);
		end
		if #order > 1 and order[#order] == m_last[m_leader] then
			table.insert(order, 1, table.remove(order));
		end
		m_orders[m_leader] = order;
	end
	m_last[m_leader] = table.remove(order);
	return m_last[m_leader];
end

local function Hang(hanger, painting)
	local frame = MegaEarthPaintings.Frames[painting.Frame];
	local width, height = UIManager:GetScreenSizeVal();
	local scale = PART * math.min((width - PANEL_WIDTH - 2 * MARGIN) / frame.FrameWidth, (height - 2 * MARGIN) / frame.FrameHeight);
	local function Size(control, w, h)
		control:SetSizeVal(math.floor(w * scale + 0.5), math.floor(h * scale + 0.5));
	end
	Size(hanger.Top, frame.Width, frame.Height);
	Size(hanger.Frame, frame.Width, frame.Height);
	Size(hanger.Picture, frame.PaintingWidth + 5, frame.PaintingHeight + 5);	-- a little of it is under the frame
	hanger.Top:SetOffsetVal(PANEL_WIDTH / 2, 0);
	if hanger.Shape ~= painting.Frame then
		hanger.Shape = painting.Frame;
		hanger.Frame:UnloadTexture();
		hanger.Frame:SetTexture(frame.Texture);
	end
	hanger.Picture:UnloadTexture();
	hanger.Picture:SetTexture(painting.Texture);
	hanger.Top:SetHide(false);
end

local function TakeDown(hanger)
	hanger.Top:SetHide(true);
	hanger.Picture:UnloadTexture();
end

local function OnShowPainting(leaderType)
	if not m_isInScene then
		local scene = ContextPtr:LookUpControl("/InGame/Diplomacy/LeaderScene");
		if scene ~= nil then
			Controls.Painting:ChangeParent(scene);
			m_isInScene = true;
		end
	end
	local width, height = UIManager:GetScreenSizeVal();
	local scale = math.max(width / WALL_WIDTH, height / WALL_HEIGHT);
	Controls.Wall:SetSizeVal(math.ceil(WALL_WIDTH * scale), math.ceil(WALL_HEIGHT * scale));
	Controls.Wall:UnloadTexture();
	Controls.Wall:SetTexture(GameInfo.DiplomacyInfo[leaderType].BackgroundImage);

	TakeDown(HANGERS.Upper);
	m_leader, m_paintings = leaderType, MegaEarthPaintings.Leaders[leaderType];
	m_time, m_isUpper, m_isChanging = 0, false, false;
	if m_paintings ~= nil then
		HANGERS.Lower.Top:SetAlpha(1);
		Hang(HANGERS.Lower, NextPainting());
	else
		TakeDown(HANGERS.Lower);
	end
	Controls.Painting:SetHide(false);
	m_answer = true;
end

local function OnHidePainting()
	Controls.Painting:SetHide(true);
	Controls.Wall:UnloadTexture();
	TakeDown(HANGERS.Lower);
	TakeDown(HANGERS.Upper);
	m_paintings = nil;
	m_answer = false;
end

-- Upper is in front of Lower. So the next painting either fades in on top, or waits below while the top one fades out.
-- If the two frames differ, the one below has to fade as well: it is not hidden, or it would stick out.
local function Change(seconds)
	m_time = m_time + seconds;
	if m_time < SECONDS_EACH then return; end
	local old = m_isUpper and HANGERS.Upper or HANGERS.Lower;
	local new = m_isUpper and HANGERS.Lower or HANGERS.Upper;
	if not m_isChanging then
		m_isChanging = true;
		new.Top:SetAlpha(0);
		Hang(new, NextPainting());
	end
	local done = math.max(0, math.min(1, (m_time - SECONDS_EACH - SECONDS_LOAD) / SECONDS_FADE));
	if old.Shape == new.Shape then
		HANGERS.Lower.Top:SetAlpha(1);
		HANGERS.Upper.Top:SetAlpha(m_isUpper and 1 - done or done);
	else
		old.Top:SetAlpha(1 - done);
		new.Top:SetAlpha(done);
	end
	if done >= 1 then
		TakeDown(old);
		m_isUpper = not m_isUpper;
		m_isChanging = false;
		m_time = 0;
	end
end

ContextPtr:SetUpdate(function(seconds)
	if m_answer then
		m_answer = false;
		LuaEvents.MegaEarth_PaintingShown();
	elseif m_paintings ~= nil and #m_paintings > 1 then
		Change(math.min(seconds or 0, 0.1));	-- a hiccup of the game must not swallow the fade
	end
end);
ContextPtr:SetHide(false);	-- an added context starts hidden, and a hidden one gets no updates
LuaEvents.MegaEarth_ShowPainting.Add(OnShowPainting);
LuaEvents.MegaEarth_HidePainting.Add(OnHidePainting);
ContextPtr:SetShutdown(function()
	LuaEvents.MegaEarth_ShowPainting.Remove(OnShowPainting);
	LuaEvents.MegaEarth_HidePainting.Remove(OnHidePainting);
end);
