"""Plays through the lobby scripts with stand-ins for the game's functions, without starting the game.

  python tools/check_lobby.py
"""
import pathlib
import re
import sys
import time

from minilua import Lua, Table, table_from, to_text

UI = pathlib.Path(__file__).resolve().parent.parent / "mods" / "MegaEarthLobby" / "UI"
TAKEN, OPEN, COMPUTER, CLOSED = "taken", "open", "computer", "closed"
INVALID_LOBBY = -1
SECOND_LEADERS = {"LEADER_CHANDRAGUPTA": "LEADER_GANDHI", "LEADER_GORGO": "LEADER_PERICLES"}  # same civilization
SCREENS = ["MainMenu", "JoiningRoom", "MainMenu/StagingRoom", "MainMenu/LoadGameMenu"]


class Event:
    def __init__(self):
        self.handlers = []

    def __call__(self, *args):
        for handler in list(self.handlers):
            handler(*args)

    def lua_get(self, name):
        return {"Add": self.handlers.append, "Remove": self.handlers.remove}[name]


class Events:
    def __init__(self):
        self.events = {}

    def lua_get(self, name):
        return self.events.setdefault(name, Event())


class Methods:
    """Lets Lua call the Python methods: slot:GetTeam()"""
    def lua_get(self, name):
        return getattr(type(self), name)


class Slot(Methods):
    def __init__(self):
        self.status, self.leader, self.team, self.ready, self.values = CLOSED, "RANDOM", -1, False, {}

    def GetSlotStatus(self): return self.status
    def SetSlotStatus(self, status): self.status = status
    def GetLeaderTypeName(self): return self.leader
    def SetLeaderTypeName(self, leader): self.leader = leader
    def SetLeaderName(self, _name): pass
    def GetTeam(self): return self.team
    def SetTeam(self, team): self.team = team
    def SetReady(self, ready): self.ready = ready
    def SetValue(self, key, value): self.values[key] = value
    def IsHumanRequired(self): return self.values.get("HUMAN_REQUIRED", False)


class Control(Methods):
    def __init__(self, hidden=True):
        self.hidden, self.text = hidden, None

    def IsHidden(self): return self.hidden
    def SetHide(self, hidden): self.hidden = hidden
    def SetText(self, text): self.text = text
    def DoAutoSize(self): pass
    def ReprocessAnchoring(self): pass


class Context(Methods):
    def __init__(self, game):
        self.game = game

    def LookUpControl(self, path): return self.game.screens.get(path.replace("/FrontEnd/", ""))
    def SetUpdate(self, function): self.game.update = function
    def SetShutdown(self, function): pass


class Parameters(Methods):
    """The parameter logic of the game's setup screens."""
    def __init__(self, values, on_change):
        self.Parameters = table_from({name: {"Values": choices and [{"Value": v} for v in choices]} for name, choices in values.items()})
        self.on_change = on_change

    def lua_get(self, name):
        return self.Parameters if name == "Parameters" else super().lua_get(name)

    def SetParameterValue(self, parameter, value):
        parameter.set("Value", value)
        name = next(k for k, v in self.Parameters.data.items() if v is parameter)
        self.on_change(name, value.get("Value") if isinstance(value, Table) else value)


class Game:
    """Keeps its state when the menu screens are reloaded, like the real one."""

    def __init__(self, owned=None, player=0, steam=True, **ticket):
        self.ticket = {"Id": "start-1", "Created": time.time(), "Room": "Mega-Earth", "Zone": 77, "Version": "ab12", **ticket}
        self.log, self.memory, self.options, self.lobbies, self.saves = [], {}, {}, [], []
        self.slots = {i: Slot() for i in range(62)}
        self.screens = {name: Control(hidden=name != "MainMenu") for name in SCREENS}
        self.session, self.player, self.pregame, self.steam, self.zone = False, player, True, steam, 77
        self.joined, self.hosted, self.loaded, self.refreshed = [], 0, None, 0
        setup = Lua()
        setup.run_file(str(UI / "MegaEarthSetup.lua"))
        self.priority = setup.globals["MegaEarthSetup"].get("AI").items_list()
        self.civilizations = {leader: leader.replace("LEADER", "CIVILIZATION") for leader in self.priority}
        self.civilizations.update({a: self.civilizations[b] for a, b in SECOND_LEADERS.items()})
        self.owned = set(self.civilizations) if owned is None else set(owned)
        self.load()

    # -- what the tests do
    def run(self, seconds):
        for _ in range(int(seconds * 10)):
            if self.update:
                self.update(0.1)

    def open_lobby(self):
        self.session = True
        self.screens["MainMenu/StagingRoom"].hidden = False

    def ai_leaders(self):
        return [slot.leader for slot in self.slots.values() if slot.status == COMPUTER]

    def status(self):
        return None if self.controls["Status"].hidden else self.controls["StatusText"].text

    def said(self, text):
        return any(text in line for line in self.log)

    # -- the game's functions
    def load(self):
        """Loads the menu screens, as the game does at the start and on the way into a lobby."""
        lua, self.update, self.events = Lua(), None, Events()
        self.controls = {"Status": Control(), "StatusText": Control()}
        status = {"SS_TAKEN": TAKEN, "SS_OPEN": OPEN, "SS_COMPUTER": COMPUTER, "SS_CLOSED": CLOSED}
        game = Table({
            "ClearEnabledMods": lambda: self.options.update(mods=[]), "AddEnabledMods": lambda mod: self.options["mods"].append(mod),
            "GetEnabledMods": lambda: table_from([{"Id": mod, "Title": mod} for mod in self.options["mods"]]),
            "SetToDefaults": lambda _mode: None, "RegenerateSeeds": lambda: None, "SetRuleSet": lambda v: self.options.update(ruleset=v),
            "SetValue": self.options.__setitem__, "GetHiddenPlayerCount": lambda: 2,
            "SetParticipatingPlayerCount": lambda n: self.options.update(players=n),
            "GetGameState": lambda: "pregame" if self.pregame else "loaded"})
        network = Table({
            "IsInternetLobbyServiceAvailable": lambda: self.steam, "IsInSession": lambda: self.session,
            "GetLocalPlayerID": lambda: self.player if self.session else -1, "IsGameHost": lambda: self.player == 0,
            "GetGameHostPlayerID": lambda: 0, "BroadcastPlayerInfo": lambda _player=None: None, "HostGame": self.host_game,
            "LeaveGame": lambda: None, "JoinGame": lambda server: self.joined.append(server) or True,
            "LoadGame": lambda file, _server: setattr(self, "loaded", file.get("Name"))})
        matchmaking = Table({
            "InitLobby": lambda _type: None, "SetGameListType": lambda _type, _search: None, "IsRefreshingGameList": lambda: False,
            "RefreshGameList": lambda: setattr(self, "refreshed", self.refreshed + 1), "GetGameList": lambda: table_from(self.lobbies)})
        lua.globals.update({
            "print": lambda *text: self.log.append(" ".join(to_text(t) for t in text)), "include": lambda name: self.include(lua, name),
            "Automation": Table({"GetSetParameter": lambda _set, key: self.memory.get(key),
                                 "SetSetParameter": lambda _set, key, value: self.memory.__setitem__(key, value)}),
            "ContextPtr": Context(self), "Controls": Table(dict(self.controls)), "LuaEvents": self.events,
            "GameConfiguration": game, "Network": network, "Matchmaking": matchmaking,
            "MapConfiguration": Table({"GetMaxMajorPlayers": lambda: 38, "GetScript": lambda: "MegaEarth"}),
            "PlayerConfigurations": Table(dict(self.slots)), "SlotStatus": Table(status), "TeamTypes": Table({"NO_TEAM": -1}),
            "GameStateTypes": Table({"GAMESTATE_PREGAME": "pregame"}), "FireWireTypes": Table({"FIREWIRE_INVALID_ID": INVALID_LOBBY}),
            "SaveLocations": Table(), "SaveTypes": Table(), "SaveFileTypes": Table(),
            "SaveLocationOptions": Table({"NORMAL": 1, "AUTOSAVE": 2, "QUICKSAVE": 4, "LOAD_METADATA": 8}),
            "Modding": Table({"IsLeaderAllowed": lambda _player, leader: not self.session or leader in self.owned,
                              "GetInstalledMods": self.installed_mods}),
            "Options": Table({"GetUserOption": lambda _group, _name: self.zone}),
            "Path": Table({"GetFileNameWithoutExtension": lambda name: name.rsplit(".", 1)[0]}),
            "UI": Table({"GetNetworkVersion": lambda: "1.0.12", "QuerySaveGameList": lambda *_: 5, "CloseFileListQuery": lambda _id: None}),
            "DB": Table({"MakeHash": hash, "ConfigurationQuery": lambda *_: table_from(
                [{"LeaderType": k, "LeaderName": "LOC_" + k, "CivilizationType": v} for k, v in self.civilizations.items()])}),
        })
        lua.run_file(str(UI / "Test.lua"))

    def include(self, lua, name):
        if name == "LobbyTypes":
            same = lambda value: value
            lua.globals.update({"MPLobbyTypes": Table({"STANDARD_INTERNET": "internet"}), "GameModeTypeForMPLobbyType": same,
                                "ServerTypeForMPLobbyType": same, "LobbyTypeForMPLobbyType": same})
        elif name == "PlayerSetupLogic":
            nothing = lambda *_: None
            options = {"Map": re.findall(r'"Map", "([^"]+)"', (UI / "MegaEarthSetup.lua").read_text()), "MapSize": ["MAPSIZE_MEGAEARTH"],
                       "GameSpeeds": ["GAMESPEED_STANDARD", "GAMESPEED_EPIC"], "NoDupeCivilizations": None, "NoDupeLeaders": None}
            lua.globals.update({
                "g_GameParameters": Parameters(options, self.options.__setitem__), "BuildHeadlessGameSetup": nothing,
                "RebuildPlayerParameters": nothing, "GameSetup_RefreshParameters": nothing, "ReleasePlayerParameters": nothing,
                "HideGameSetup": nothing, "GetPlayerParameters": self.player_parameters})
        elif name == "MegaEarthTicket":
            lua.globals["MegaEarthTicket"] = table_from(self.ticket)
        else:
            lua.run_file(str(UI / (name + ".lua")))

    def player_parameters(self, player):
        def change(name, value):
            if name == "PlayerLeader":
                self.slots[player].leader = value
            else:
                self.slots[player].values[name] = value
        return Parameters({"PlayerLeader": ["RANDOM"] + list(self.civilizations), "PlayerDifficulty": ["DIFFICULTY_PRINCE", "DIFFICULTY_KING"]}, change)

    def installed_mods(self):
        ours = re.findall(r'"([0-9a-f-]{36})"', (UI / "MegaEarthSetup.lua").read_text())
        return table_from([{"Id": mod.upper()} for mod in ours] + [{"Id": "dlc", "Official": True, "Enabled": True},
                          {"Id": "dlc-off", "Official": True, "Enabled": False}, {"Id": "other", "Official": False, "Enabled": True}])

    def host_game(self, _server):
        """The real game also resets the host's leader and closes the slots that are still empty."""
        self.hosted += 1
        self.slots[0].leader = "RANDOM"
        for slot in self.slots.values():
            if slot.status == OPEN:
                slot.status = CLOSED


def hosted(**options):
    game = Game(**{"Mode": "HOST", "Humans": 2, "AICount": 25, "AIDifficulty": "DIFFICULTY_PRINCE", "SameTeam": True,
                   "Options": [["GameSpeeds", "GAMESPEED_EPIC"]], **options})
    game.run(5)
    assert game.hosted == 1, game.log
    game.load()  # the menu screens are reloaded on the way
    game.open_lobby()
    game.run(8)
    assert game.said("LOBBY OPEN as host"), game.log
    return game


def check_hosting():
    game = hosted()
    assert game.options["GameSpeeds"] == "GAMESPEED_EPIC" and game.options["MapSize"] == "MAPSIZE_MEGAEARTH"
    assert game.options["GAME_NAME"] == "Mega Earth Co-op ab12 [Mega-Earth]" and game.options["players"] == 2 + 25 + 2
    assert len(game.options["mods"]) == 6 and "dlc" in game.options["mods"]
    assert [s.status for s in game.slots.values()][:28] == [TAKEN, OPEN] + [COMPUTER] * 25 + [CLOSED]
    assert game.ai_leaders().count("RANDOM") == 0 and len(set(game.ai_leaders())) == 25
    assert all(s.values["PlayerDifficulty"] == "DIFFICULTY_PRINCE" for s in game.slots.values() if s.status == COMPUTER)
    assert game.slots[1].IsHumanRequired() and game.slots[0].team == 0 and game.status() is None
    assert game.slots[0].leader in game.civilizations and not game.said("ERROR")


def check_ai_makes_room():
    game = hosted()
    game.slots[0].leader = "LEADER_HOJO"
    game.run(1)
    assert "LEADER_HOJO" not in game.ai_leaders() and len(set(game.ai_leaders())) == 25
    game.slots[0].leader = "LEADER_CHANDRAGUPTA"  # another leader of the same civilization counts as well
    game.run(1)
    assert "LEADER_HOJO" in game.ai_leaders() and "LEADER_GANDHI" not in game.ai_leaders()
    game.slots[1].status, game.slots[1].leader = TAKEN, "LEADER_QIN"  # the friend joins and picks
    game.run(1)
    assert "LEADER_QIN" not in game.ai_leaders() and len(set(game.ai_leaders())) == 25
    game.slots[0].leader = game.ai_leaders()[-1]
    game.run(1)
    assert game.slots[0].leader not in game.ai_leaders() and "LEADER_GANDHI" in game.ai_leaders()
    game.run(10)
    changes = len(game.log)
    game.run(10)
    assert len(game.log) == changes, "the line-up does not come to rest"
    picked = {game.civilizations[game.slots[i].leader] for i in (0, 1)}
    for leader, player in zip(game.priority, range(2, 27)):
        if game.civilizations[leader] not in picked:
            assert game.slots[player].leader == leader, "an AI player did not get its own civilization back"


def check_only_owned_leaders():
    game = Game(player=0)
    owned = [leader for leader in game.civilizations if leader not in ("LEADER_T_ROOSEVELT", "LEADER_KUPE", "LEADER_GANDHI")]
    game = hosted(owned=owned)
    assert len(game.ai_leaders()) == 25 and set(game.ai_leaders()) <= set(owned), game.ai_leaders()
    game = hosted(owned=game.priority[:20])
    assert len(game.ai_leaders()) == 19 and game.slots[0].leader not in game.ai_leaders() and game.said("slot closed")


def check_changes_by_hand():
    game = hosted()
    game.slots[5].leader = "RANDOM"
    game.slots[6].status = CLOSED
    game.slots[1].status = COMPUTER
    game.slots[1].leader = "RANDOM"
    game.run(1)
    assert "RANDOM" not in game.ai_leaders() and game.slots[6].status == CLOSED and not game.slots[1].IsHumanRequired()
    game.slots[0].team = 3  # the team stays as the player sets it
    game.slots[1].status = CLOSED  # and so does the friend's slot
    game.run(1)
    assert game.slots[0].team == 3 and game.slots[1].status == CLOSED


def check_joining():
    room = {"serverID": 9, "serverName": "Mega Earth Co-op ab12 [mega-earth]", "GameVersion": "1.0.12", "Initialized": 4}
    game = Game(Mode="JOIN", player=1)
    game.run(20)
    assert game.refreshed > 2 and not game.joined and "Looking for" in game.status()
    game.lobbies = [{**room, "Initialized": INVALID_LOBBY}]
    game.run(10)
    assert not game.joined
    game.lobbies = [room]
    game.run(10)
    assert game.joined == [9]
    game.slots[0].status = game.slots[1].status = TAKEN
    game.slots[0].leader, game.slots[0].team = "LEADER_HOJO", 0
    game.load()
    game.open_lobby()
    game.run(8)
    assert game.said("LOBBY OPEN as guest, slot 1") and game.slots[1].team == 0 and game.slots[1].leader in game.owned
    game.session = False
    game.run(2)
    game.load()
    assert game.update is None, "a used ticket must not start again"

    for other, message in (({"GameVersion": "1.0.11"}, "Update the older one"), ({"serverName": "Mega Earth Co-op cd34 [mega-earth]"}, "different versions")):
        game = Game(Mode="JOIN", player=1)
        game.lobbies = [{**room, **other}]
        game.run(10)
        assert not game.joined and message in game.status(), game.status()
    game = Game(Mode="JOIN", player=1)  # the launcher could not set the zone: only the name counts
    game.zone = 0
    game.lobbies = [{**room, "serverName": "Somebody else's game"}]
    game.run(10)
    assert not game.joined
    game.lobbies.append(room)
    game.run(10)
    assert game.joined == [9]


def check_failed_join_is_repeated():
    game = Game(Mode="JOIN", player=1)
    game.lobbies = [{"serverID": 9, "serverName": "Mega Earth Co-op ab12 [mega-earth]", "GameVersion": "1.0.12", "Initialized": 4}]
    game.run(400)
    assert len(game.joined) == 5 and "could not be opened" in game.status()


def check_saved_game():
    for saved, expected in (("Catherine 12 1000 BC", "Catherine 12 1000 BC.Civ6Save"), ("Missing", None)):
        game = Game(Mode="HOST", SavedGame=saved)
        game.run(4)
        files = [{"Name": "AutoSave_0001.Civ6Save"}, {"Name": "Catherine 12 1000 BC.Civ6Save"}]
        game.events.lua_get("FileListQueryResults")(table_from(files), 5)
        assert game.loaded == expected and game.hosted == 0
        if expected is None:
            assert "was not found" in game.status()
            continue
        game.pregame = False
        game.slots[0].status, game.slots[0].leader = TAKEN, "LEADER_HOJO"
        game.slots[1].status, game.slots[1].leader = COMPUTER, "LEADER_HOJO"
        game.open_lobby()
        game.run(8)
        assert game.said("saved game true") and game.slots[1].leader == "LEADER_HOJO", "a saved game must not be changed"


def check_waiting_and_errors():
    game = Game(Mode="HOST", steam=False)
    game.run(5)
    assert "Waiting for Steam" in game.status()
    game.run(30)
    assert "no connection to Steam" in game.status()
    game.steam = True
    game.run(5)
    assert game.hosted == 1
    assert Game(Mode="NONE").update is None and Game(Mode="HOST", Created=time.time() - 3600).update is None
    game = Game(Mode="HOST")
    game.screens = None  # makes the script fail
    game.run(5)
    assert "script failed" in game.status() and len([line for line in game.log if "script failed" in line]) == 1


def main():
    failed = 0
    for name, check in [(n, f) for n, f in globals().items() if n.startswith("check_")]:
        try:
            check()
            print("ok     " + name[6:].replace("_", " "))
        except Exception as error:
            failed += 1
            print("FAILED %s: %s: %s" % (name[6:].replace("_", " "), type(error).__name__, str(error)[-1500:]))
    print("FAIL" if failed else "PASS")
    return failed


if __name__ == "__main__":
    sys.exit(main())
