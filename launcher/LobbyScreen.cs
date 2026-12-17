using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace MegaEarthCoop
{
    /// <summary>
    /// The game's multiplayer lobby has a fixed limit of 12 players. This writes a copy of the lobby screen
    /// with a higher limit into the lobby mod, made from the game's own file on this PC.
    /// </summary>
    internal static class LobbyScreen
    {
        // 64 players fit in a game. The Free Cities and the barbarians take two of them.
        private const string Limit = "62";

        private static readonly KeyValuePair<string, string>[] Changes =
        {
            new KeyValuePair<string, string>("local MAX_EVER_PLAYERS : number = 12;", "local MAX_EVER_PLAYERS : number = " + Limit + ";"),
            new KeyValuePair<string, string>("math.min(MapConfiguration.GetMaxMajorPlayers(), 12)", "math.min(MapConfiguration.GetMaxMajorPlayers(), " + Limit + ")"),
            // Without this, every player after the eighth is marked "Unsupported." in red.
            new KeyValuePair<string, string>("local MAX_SUPPORTED_PLAYERS : number = 8;", "local MAX_SUPPORTED_PLAYERS : number = " + Limit + ";"),
        };

        public static void Write(string gameFolder, string output)
        {
            var text = File.ReadAllText(Path.Combine(gameFolder, "Base", "Assets", "UI", "FrontEnd", "Multiplayer", "StagingRoom.lua"));
            foreach (var change in Changes)
            {
                int at = text.IndexOf(change.Key, StringComparison.Ordinal);
                if (at < 0 || text.IndexOf(change.Key, at + 1, StringComparison.Ordinal) >= 0)
                    throw new InvalidDataException("The lobby screen changed in a game update (" + change.Key + ").");
                text = text.Replace(change.Key, change.Value);
            }
            File.WriteAllText(output, text, new UTF8Encoding(false));
        }
    }
}
